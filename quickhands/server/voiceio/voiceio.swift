// voiceio: records the mic and plays speech through one AVAudioEngine with macOS voice processing,
// so the Mac's own speech is cancelled from what the mic hears. Run with no arguments for usage.
import AVFoundation
import CoreAudio

let usage = """
usage: voiceio --socket PATH [--no-vp]
  stdout  int16 little-endian mono 16 kHz microphone audio, and nothing else
  stderr  log lines, the first is "READY vp=1" or "READY vp=0 reason=<word>"
  socket  PLAY <id> <sample_rate> <nsamples>\\n then nsamples (>= 1) float32 LE mono samples
          STOP\\n drops all playback, PING\\n answers PONG\\n
          events to the PLAY sender: STARTED|FINISHED|STOPPED <id> <unix_time>\\n
  exits when stdin closes, or on SIGTERM or SIGINT
"""

let options = parseArguments(CommandLine.arguments)
signal(SIGPIPE, SIG_IGN)

let audio = AudioIO(voiceProcessingAllowed: !options.noVoiceProcessing)
let engineStatus = audio.start()
let listener = listenOnUnixSocket(at: options.socketPath)
logLine("READY \(engineStatus.summary)")
if let error = engineStatus.error { logLine(error) }

acceptClients(on: listener, audio: audio)
exitWhenStdinCloses()
let signalSources = exitOnSignals()
dispatchMain()

struct Options {
    var socketPath = ""
    var noVoiceProcessing = false
}

func parseArguments(_ arguments: [String]) -> Options {
    var options = Options()
    var rest = arguments.dropFirst()

    while let argument = rest.popFirst() {
        switch argument {
        case "--socket": options.socketPath = rest.popFirst() ?? ""
        case "--no-vp": options.noVoiceProcessing = true
        default: exitWithUsage()
        }
    }

    if options.socketPath.isEmpty { exitWithUsage() }
    return options
}

func exitWithUsage() -> Never {
    fputs(usage + "\n", stderr)
    exit(2)
}

/// Owns the engine: the mic tap that feeds stdout, and the player node whose audio voice processing cancels.
/// All playback state lives on `queue`.
final class AudioIO {
    private let voiceProcessingAllowed: Bool
    private let queue = DispatchQueue(label: "voiceio.audio")
    private var engine: AVAudioEngine?
    private var player = AVAudioPlayerNode()
    private var playerFormat = AVAudioFormat(standardFormatWithSampleRate: 48000, channels: 1)!
    private var configurationObserver: NSObjectProtocol?
    private var queuedItems: [PlaybackItem] = []
    private var scheduledEnd: AVAudioFramePosition = 0

    init(voiceProcessingAllowed: Bool) {
        self.voiceProcessingAllowed = voiceProcessingAllowed
    }

    /// Starts the engine. `summary` is the READY suffix, `error` explains a fallback to vp=0.
    func start() -> (summary: String, error: String?) {
        queue.sync { startEngine() }
    }

    func play(id: String, sampleRate: Double, samples: Data, for client: Client) {
        queue.async {
            self.schedule(PlaybackItem(id: id, client: client), samples: samples, sampleRate: sampleRate)
        }
    }

    func stopPlayback() {
        queue.async { self.dropQueuedItems() }
    }

    private func startEngine() -> (summary: String, error: String?) {
        if let reason = reasonToSkipVoiceProcessing() {
            runEngineOrExit(voiceProcessing: false)
            return ("vp=0 reason=\(reason)", nil)
        }

        do {
            try runEngine(voiceProcessing: true)
            return ("vp=1", nil)
        } catch {
            runEngineOrExit(voiceProcessing: false)
            return ("vp=0 reason=error", "voice processing failed: \(error)")
        }
    }

    // Headsets don't echo, and voice processing would force them into low-quality call mode.
    private func reasonToSkipVoiceProcessing() -> String? {
        if !voiceProcessingAllowed { return "disabled" }
        if defaultOutputIsBluetooth() { return "bluetooth" }
        return nil
    }

    private func runEngineOrExit(voiceProcessing: Bool) {
        do {
            try runEngine(voiceProcessing: voiceProcessing)
        } catch {
            logLine("audio engine failed to start: \(error)")
            exit(1)
        }
    }

    private func runEngine(voiceProcessing: Bool) throws {
        let engine = AVAudioEngine()
        _ = engine.mainMixerNode  // voice processing fails to start (-10875) unless the output graph exists first

        if voiceProcessing {
            try engine.inputNode.setVoiceProcessingEnabled(true)
            engine.inputNode.voiceProcessingOtherAudioDuckingConfiguration =
                AVAudioVoiceProcessingOtherAudioDuckingConfiguration(enableAdvancedDucking: false, duckingLevel: .min)
        }

        let player = AVAudioPlayerNode()
        let mixerRate = engine.mainMixerNode.outputFormat(forBus: 0).sampleRate
        let format = AVAudioFormat(standardFormatWithSampleRate: mixerRate, channels: 1)!
        engine.attach(player)
        engine.connect(player, to: engine.mainMixerNode, format: format)

        try streamMicrophoneToStdout(from: engine.inputNode)
        do {
            try engine.start()
        } catch {
            engine.inputNode.removeTap(onBus: 0)
            throw error
        }
        player.play()

        self.engine = engine
        self.player = player
        playerFormat = format
        scheduledEnd = 0
        configurationObserver = NotificationCenter.default.addObserver(
            forName: .AVAudioEngineConfigurationChange, object: engine, queue: nil
        ) { [weak self, weak engine] _ in
            self?.queue.async { self?.restartEngine(afterChangeTo: engine) }
        }
    }

    private func restartEngine(afterChangeTo changed: AVAudioEngine?) {
        guard let changed, changed === engine else { return }
        logLine("audio configuration changed, restarting the engine")

        dropQueuedItems()
        tearDownEngine()

        let status = startEngine()
        logLine("RESTARTED \(status.summary)")
        if let error = status.error { logLine(error) }
    }

    private func tearDownEngine() {
        if let configurationObserver { NotificationCenter.default.removeObserver(configurationObserver) }
        engine?.inputNode.removeTap(onBus: 0)
        engine?.stop()
        engine = nil
    }

    private func schedule(_ item: PlaybackItem, samples: Data, sampleRate: Double) {
        guard let buffer = convertForPlayer(samples, sampleRate: sampleRate) else {
            logLine("could not convert audio for \(item.id)")
            item.client.send("STOPPED \(item.id) \(formatTime(unixNow()))")
            return
        }

        let start = nextStart()
        item.startTime = start.unixTime
        scheduledEnd = start.sample + AVAudioFramePosition(buffer.frameLength)
        queuedItems.append(item)

        let at = AVAudioTime(sampleTime: start.sample, atRate: playerFormat.sampleRate)
        player.scheduleBuffer(buffer, at: at, options: [], completionCallbackType: .dataPlayedBack) { [weak self] _ in
            let finishedAt = unixNow()
            self?.queue.async { self?.finish(item, at: finishedAt) }
        }

        queue.asyncAfter(deadline: .now() + max(0, start.unixTime - unixNow())) { [weak self] in
            guard let self, self.queuedItems.contains(where: { $0 === item }) else { return }
            self.sendStartedIfNeeded(item)
        }
    }

    // The player timeline keeps running while idle, so an item starts just after the next render or right
    // after the audio already queued. Its unix time comes from the last render's host time.
    private func nextStart() -> (sample: AVAudioFramePosition, unixTime: Double) {
        let rate = playerFormat.sampleRate
        guard let renderTime = player.lastRenderTime, renderTime.isHostTimeValid,
              let playerTime = player.playerTime(forNodeTime: renderTime) else {
            // shortcut: before the first render the start time is only approximate, fine since it lasts ~10 ms
            return (scheduledEnd, unixNow())
        }

        let schedulingLead = AVAudioFramePosition(0.05 * rate)
        let sample = max(scheduledEnd, playerTime.sampleTime + schedulingLead)
        let renderSecondsAgo = AVAudioTime.seconds(forHostTime: mach_absolute_time())
            - AVAudioTime.seconds(forHostTime: renderTime.hostTime)
        let outputLatency = engine?.outputNode.presentationLatency ?? 0
        let unixTime = unixNow() - renderSecondsAgo + Double(sample - playerTime.sampleTime) / rate + outputLatency
        return (sample, unixTime)
    }

    private func finish(_ item: PlaybackItem, at unixTime: Double) {
        guard let index = queuedItems.firstIndex(where: { $0 === item }) else { return }
        queuedItems.remove(at: index)

        sendStartedIfNeeded(item)
        item.client.send("FINISHED \(item.id) \(formatTime(unixTime))")
    }

    private func sendStartedIfNeeded(_ item: PlaybackItem) {
        if item.startedSent { return }
        item.startedSent = true
        item.client.send("STARTED \(item.id) \(formatTime(item.startTime))")
    }

    private func dropQueuedItems() {
        let dropped = queuedItems
        queuedItems = []

        // stop() also fires the dropped buffers' completions, which finish() ignores since they are no longer queued.
        player.stop()
        player.play()
        scheduledEnd = 0

        let now = formatTime(unixNow())
        for item in dropped { item.client.send("STOPPED \(item.id) \(now)") }
    }

    private func convertForPlayer(_ samples: Data, sampleRate: Double) -> AVAudioPCMBuffer? {
        let frameCount = AVAudioFrameCount(samples.count / 4)
        guard let inputFormat = AVAudioFormat(standardFormatWithSampleRate: sampleRate, channels: 1),
              let input = AVAudioPCMBuffer(pcmFormat: inputFormat, frameCapacity: frameCount),
              let converter = AVAudioConverter(from: inputFormat, to: playerFormat) else { return nil }

        input.frameLength = frameCount
        _ = samples.copyBytes(to: UnsafeMutableBufferPointer(start: input.floatChannelData![0], count: Int(frameCount)))

        let capacity = AVAudioFrameCount(Double(frameCount) * playerFormat.sampleRate / sampleRate) + 64
        return convert(input, with: converter, capacity: capacity, isLastInput: true)
    }
}

final class PlaybackItem {
    let id: String
    let client: Client
    var startTime = 0.0
    var startedSent = false

    init(id: String, client: Client) {
        self.id = id
        self.client = client
    }
}

func defaultOutputIsBluetooth() -> Bool {
    var address = AudioObjectPropertyAddress(
        mSelector: kAudioHardwarePropertyDefaultOutputDevice,
        mScope: kAudioObjectPropertyScopeGlobal,
        mElement: kAudioObjectPropertyElementMain)
    var device = AudioDeviceID(0)
    var size = UInt32(MemoryLayout<AudioDeviceID>.size)
    guard AudioObjectGetPropertyData(AudioObjectID(kAudioObjectSystemObject), &address, 0, nil, &size, &device) == noErr
    else { return false }

    address.mSelector = kAudioDevicePropertyTransportType
    var transport = UInt32(0)
    size = UInt32(MemoryLayout<UInt32>.size)
    guard AudioObjectGetPropertyData(device, &address, 0, nil, &size, &transport) == noErr else { return false }

    return transport == kAudioDeviceTransportTypeBluetooth || transport == kAudioDeviceTransportTypeBluetoothLE
}

/// Taps the mic and writes channel 0 (the processed voice when voice processing is on) to stdout as 16 kHz int16.
func streamMicrophoneToStdout(from input: AVAudioInputNode) throws {
    let format = input.outputFormat(forBus: 0)
    let monoFormat = AVAudioFormat(standardFormatWithSampleRate: format.sampleRate, channels: 1)
    let outputFormat = AVAudioFormat(commonFormat: .pcmFormatInt16, sampleRate: 16000, channels: 1, interleaved: true)!
    guard format.channelCount > 0, let monoFormat,
          let converter = AVAudioConverter(from: monoFormat, to: outputFormat)
    else { throw VoiceIOError(description: "no usable microphone input (format \(format))") }

    input.installTap(onBus: 0, bufferSize: 1440, format: format) { buffer, _ in
        guard let mono = AVAudioPCMBuffer(pcmFormat: monoFormat, frameCapacity: buffer.frameLength) else { return }
        mono.frameLength = buffer.frameLength
        memcpy(mono.floatChannelData![0], buffer.floatChannelData![0], Int(buffer.frameLength) * 4)

        let capacity = AVAudioFrameCount(Double(buffer.frameLength) * 16000 / format.sampleRate) + 64
        guard let pcm = convert(mono, with: converter, capacity: capacity, isLastInput: false) else { return }
        writeToStdout(pcm.int16ChannelData![0], byteCount: Int(pcm.frameLength) * 2)
    }
}

struct VoiceIOError: Error, CustomStringConvertible {
    let description: String
}

/// Feeds one buffer through `converter`. A converter that is not given its last input keeps its resampler
/// state, so consecutive mic buffers join without clicks.
func convert(_ input: AVAudioPCMBuffer, with converter: AVAudioConverter, capacity: AVAudioFrameCount,
             isLastInput: Bool) -> AVAudioPCMBuffer? {
    guard let output = AVAudioPCMBuffer(pcmFormat: converter.outputFormat, frameCapacity: capacity) else { return nil }

    var inputGiven = false
    var error: NSError?
    let status = converter.convert(to: output, error: &error) { _, inputStatus in
        if inputGiven {
            inputStatus.pointee = isLastInput ? .endOfStream : .noDataNow
            return nil
        }
        inputGiven = true
        inputStatus.pointee = .haveData
        return input
    }

    return status == .error ? nil : output
}

func writeToStdout(_ bytes: UnsafeRawPointer, byteCount: Int) {
    var offset = 0
    while offset < byteCount {
        let written = write(STDOUT_FILENO, bytes + offset, byteCount - offset)
        if written < 0 && errno == EINTR { continue }
        if written <= 0 { shutDown("stdout closed") }
        offset += written
    }
}

func listenOnUnixSocket(at path: String) -> Int32 {
    var address = sockaddr_un()
    address.sun_family = sa_family_t(AF_UNIX)
    guard path.utf8.count < MemoryLayout.size(ofValue: address.sun_path) else {
        logLine("socket path is too long: \(path)")
        exit(2)
    }
    withUnsafeMutableBytes(of: &address.sun_path) { $0.copyBytes(from: path.utf8) }

    unlink(path)
    let listener = socket(AF_UNIX, SOCK_STREAM, 0)
    let bound = withUnsafePointer(to: &address) {
        $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
            bind(listener, $0, socklen_t(MemoryLayout<sockaddr_un>.size))
        }
    }
    guard listener >= 0, bound == 0, chmod(path, 0o600) == 0, listen(listener, 16) == 0 else {
        logLine("could not listen on \(path): \(String(cString: strerror(errno)))")
        exit(1)
    }

    return listener
}

func acceptClients(on listener: Int32, audio: AudioIO) {
    Thread {
        while true {
            let connection = accept(listener, nil, nil)
            if connection < 0 && errno == EINTR { continue }
            if connection < 0 { shutDown("accept failed: \(String(cString: strerror(errno)))") }
            Thread { serve(Client(fd: connection), audio: audio) }.start()
        }
    }.start()
}

func serve(_ client: Client, audio: AudioIO) {
    defer { client.close() }

    while let line = client.readLine() {
        let words = line.split(separator: " ").map(String.init)
        switch words.first {
        case "PING":
            client.send("PONG")
        case "STOP":
            audio.stopPlayback()
        case "PLAY":
            guard let request = PlayRequest(words), let samples = client.readBytes(request.sampleCount * 4) else {
                logLine("bad PLAY, closing the connection: \(line.prefix(80))")
                return
            }
            audio.play(id: request.id, sampleRate: request.sampleRate, samples: samples, for: client)
        default:
            logLine("unknown command, closing the connection: \(line.prefix(80))")
            return
        }
    }
}

struct PlayRequest {
    let id: String
    let sampleRate: Double
    let sampleCount: Int

    init?(_ words: [String]) {
        guard words.count == 4, let sampleRate = Double(words[2]), (8000...192_000).contains(sampleRate),
              let sampleCount = Int(words[3]), sampleCount >= 1, sampleCount <= Int(sampleRate * 600)
        else { return nil }
        id = words[1]
        self.sampleRate = sampleRate
        self.sampleCount = sampleCount
    }
}

/// One socket connection. Reads happen on its own thread, sends come from the audio queue.
final class Client {
    private let fd: Int32
    private var received = Data()
    private let sendLock = NSLock()
    private var closed = false

    init(fd: Int32) {
        self.fd = fd
    }

    func readLine() -> String? {
        while true {
            if let newline = received.firstIndex(of: 0x0A) {
                let line = String(decoding: received[received.startIndex..<newline], as: UTF8.self)
                received = Data(received[(newline + 1)...])
                return line
            }
            guard receiveMore() else { return nil }
        }
    }

    func readBytes(_ count: Int) -> Data? {
        while received.count < count {
            guard receiveMore() else { return nil }
        }

        let bytes = Data(received.prefix(count))
        received = Data(received.dropFirst(count))
        return bytes
    }

    // Closing under the lock means a late event can never land on a reused file descriptor.
    func send(_ line: String) {
        sendLock.lock()
        defer { sendLock.unlock() }
        if closed { return }

        let bytes = Array((line + "\n").utf8)
        _ = bytes.withUnsafeBytes { Darwin.send(fd, $0.baseAddress, $0.count, 0) }
    }

    func close() {
        sendLock.lock()
        closed = true
        Darwin.close(fd)
        sendLock.unlock()
    }

    private func receiveMore() -> Bool {
        var chunk = [UInt8](repeating: 0, count: 65536)
        while true {
            let count = recv(fd, &chunk, chunk.count, 0)
            if count < 0 && errno == EINTR { continue }
            if count <= 0 { return false }
            received.append(contentsOf: chunk[0..<count])
            return true
        }
    }
}

// stdin is a pipe from the parent, so EOF means the parent has gone.
func exitWhenStdinCloses() {
    Thread {
        var scratch = [UInt8](repeating: 0, count: 256)
        while true {
            let count = read(STDIN_FILENO, &scratch, scratch.count)
            if count > 0 || (count < 0 && errno == EINTR) { continue }
            shutDown("stdin closed")
        }
    }.start()
}

func exitOnSignals() -> [DispatchSourceSignal] {
    [SIGTERM, SIGINT].map { signalNumber in
        signal(signalNumber, SIG_IGN)
        let source = DispatchSource.makeSignalSource(signal: signalNumber, queue: .main)
        source.setEventHandler { shutDown("signal \(signalNumber)") }
        source.resume()
        return source
    }
}

func shutDown(_ reason: String) -> Never {
    logLine("exiting: \(reason)")
    unlink(options.socketPath)
    exit(0)
}

func logLine(_ message: String) {
    fputs(message + "\n", stderr)
}

func unixNow() -> Double {
    Date().timeIntervalSince1970
}

func formatTime(_ unixTime: Double) -> String {
    String(format: "%.6f", unixTime)
}
