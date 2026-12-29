// quickhands-transcribe: speech to text with Parakeet TDT Ultra on the Neural Engine, for the voice listener.
// Given wav files it follows speechbench.swift's contract instead, so the benchmark harness can compare engines.
import FluidAudio
import Foundation

let usage = """
usage: quickhands-transcribe [--vocab Claude,quickhands] --serve
       quickhands-transcribe [--vocab Claude,quickhands] file1.wav [file2.wav ...]
       quickhands-transcribe --selftest
  --serve  prints READY once the models are loaded, then answers each request on stdin,
           "TRANSCRIBE <id> <n>" and a newline followed by n int16 little-endian mono 16 kHz samples,
           with one JSON line on stdout: {"id", "text", "confidence" 0..1, "ms" transcription wall time}
  files    one JSON line per file on stdout: {"file", "text", "confidence", "ms"}
  stderr   {"load_ms": first model load} at start, {"peak_rss_mb": ...} at the end
  models   FluidAudio's default cache (~/Library/Application Support/FluidAudio/Models)
"""

let sampleRate = 16_000
let options = parseArguments(CommandLine.arguments)

do {
    if options.selfTest {
        try await runSelfTest()
    } else if options.serve {
        try await serve(vocabulary: options.vocabulary)
    } else {
        try await transcribeAll(options.files, vocabulary: options.vocabulary)
    }
    logLine(#"{"peak_rss_mb": \#(peakResidentMegabytes())}"#)
} catch {
    logLine("quickhands-transcribe: \(error)")
    exit(1)
}

struct Options {
    var vocabulary: [String] = []
    var files: [String] = []
    var serve = false
    var selfTest = false
}

struct Transcript: Encodable {
    var file: String?
    var id: Int?
    let text: String
    let confidence: Double
    let ms: Int
}

struct Engine {
    let asr: AsrManager
    let vocabularySession: VocabularyBoostingSession?
}

func parseArguments(_ arguments: [String]) -> Options {
    var options = Options()
    var rest = arguments.dropFirst()

    while let argument = rest.popFirst() {
        switch argument {
        case "--vocab":
            guard let list = rest.popFirst() else { exitWithUsage() }
            options.vocabulary = list.split(separator: ",").map { $0.trimmingCharacters(in: .whitespaces) }
        case "--serve":
            options.serve = true
        case "--selftest":
            options.selfTest = true
        case let flag where flag.hasPrefix("-"):
            exitWithUsage()
        default:
            options.files.append(argument)
        }
    }

    if options.serve || options.selfTest {
        if !options.files.isEmpty { exitWithUsage() }
    } else if options.files.isEmpty {
        exitWithUsage()
    }
    return options
}

func exitWithUsage() -> Never {
    FileHandle.standardError.write(Data((usage + "\n").utf8))
    exit(2)
}

func serve(vocabulary: [String]) async throws {
    let engine = try await loadEngineTimed(vocabulary: vocabulary)
    print("READY")
    fflush(stdout)

    while let request = readLine() {
        let (id, count) = try parseRequest(request)
        var transcript = try await transcribe(try readSamples(count), with: engine)
        transcript.id = id
        print(try jsonLine(transcript))
        fflush(stdout)
    }
}

func parseRequest(_ line: String) throws -> (id: Int, count: Int) {
    let parts = line.split(separator: " ")
    guard parts.count == 3, parts[0] == "TRANSCRIBE", let id = Int(parts[1]), let count = Int(parts[2]), count >= 0
    else { throw TranscribeError("bad request \(line.debugDescription)") }
    return (id, count)
}

// Reads through the same stdio buffer as readLine, so no audio bytes are lost to it.
func readSamples(_ count: Int) throws -> [Float] {
    var raw = [Int16](repeating: 0, count: count)
    let got = raw.withUnsafeMutableBytes { fread($0.baseAddress, 2, count, stdin) }
    guard got == count else { throw TranscribeError("stdin ended after \(got) of \(count) samples") }
    return raw.map { Float(Int16(littleEndian: $0)) / 32768 }
}

func transcribeAll(_ files: [String], vocabulary: [String]) async throws {
    let engine = try await loadEngineTimed(vocabulary: vocabulary)

    for file in files {
        var transcript = try await transcribe(try AudioConverter().resampleAudioFile(path: file), with: engine)
        transcript.file = file
        print(try jsonLine(transcript))
        fflush(stdout)
    }
}

func loadEngineTimed(vocabulary: [String]) async throws -> Engine {
    let loadStarted = ContinuousClock.now
    let engine = try await loadEngine(vocabulary: vocabulary)
    logLine(#"{"load_ms": \#(milliseconds(since: loadStarted))}"#)
    return engine
}

// The vocabulary needs a separate CTC encoder, because Ultra is a pure TDT model with no CTC head of its own.
func loadEngine(vocabulary: [String]) async throws -> Engine {
    let models = try await AsrModels.downloadAndLoad(version: .ultra)
    let asr = AsrManager(config: .default)
    try await asr.loadModels(models)

    guard !vocabulary.isEmpty else { return Engine(asr: asr, vocabularySession: nil) }

    let ctcModels = try await CtcModels.downloadAndLoad(variant: .ctc110m)
    let context = CustomVocabularyContext(terms: vocabulary.map { CustomVocabularyTerm(text: $0) })
    let session = try await VocabularyBoostingSession(vocabulary: context, ctcModels: ctcModels)
    return Engine(asr: asr, vocabularySession: session)
}

func transcribe(_ audio: [Float], with engine: Engine) async throws -> Transcript {
    let started = ContinuousClock.now
    let samples = paddedToMinimumLength(audio)
    var decoderState = TdtDecoderState.make(decoderLayers: await engine.asr.decoderLayerCount)
    let result = try await engine.asr.transcribe(samples, decoderState: &decoderState)

    var text = result.text
    if let session = engine.vocabularySession,
       let rescored = await session.rescore(
           text: result.text, tokenTimings: result.tokenTimings ?? [], audioSamples: samples) {
        text = rescored.text
    }

    return Transcript(
        text: text.trimmingCharacters(in: .whitespacesAndNewlines),
        confidence: Double(result.confidence),
        ms: milliseconds(since: started))
}

// Parakeet refuses audio under 0.3 s, and trailing silence changes nothing in the transcript.
func paddedToMinimumLength(_ samples: [Float]) -> [Float] {
    let minimum = ASRConstants.minimumRequiredSamples(forSampleRate: sampleRate)
    return samples + [Float](repeating: 0, count: max(0, minimum - samples.count))
}

func runSelfTest() async throws {
    let clip = try makeSayClip("Claude, open a pull request for this branch.")
    defer { try? FileManager.default.removeItem(atPath: clip) }

    let engine = try await loadEngine(vocabulary: ["Claude"])
    var transcript = try await transcribe(try AudioConverter().resampleAudioFile(path: clip), with: engine)
    transcript.file = clip
    print(try jsonLine(transcript))

    guard transcript.text.lowercased().contains("branch") else {
        throw TranscribeError("selftest failed: expected \"branch\" in \(transcript.text.debugDescription)")
    }
    logLine("selftest ok")
}

// Speaks the text with `say` into a 16 kHz mono int16 wav in the temporary directory.
func makeSayClip(_ text: String) throws -> String {
    let path = NSTemporaryDirectory() + "quickhands-transcribe-selftest-\(getpid()).wav"
    try runTool("/usr/bin/say", ["--file-format=WAVE", "--data-format=LEI16@16000", "-o", path, text])
    return path
}

func runTool(_ executable: String, _ arguments: [String]) throws {
    let process = Process()
    process.executableURL = URL(fileURLWithPath: executable)
    process.arguments = arguments
    try process.run()
    process.waitUntilExit()
    guard process.terminationStatus == 0 else {
        throw TranscribeError("\(executable) exited \(process.terminationStatus)")
    }
}

func jsonLine(_ transcript: Transcript) throws -> String {
    let encoder = JSONEncoder()
    encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
    return String(decoding: try encoder.encode(transcript), as: UTF8.self)
}

func milliseconds(since start: ContinuousClock.Instant) -> Int {
    let elapsed = ContinuousClock.now - start
    return Int(elapsed.components.seconds * 1000 + elapsed.components.attoseconds / 1_000_000_000_000_000)
}

// ru_maxrss is in bytes on macOS.
func peakResidentMegabytes() -> Int {
    var usage = rusage()
    getrusage(RUSAGE_SELF, &usage)
    return Int(usage.ru_maxrss) / 1_048_576
}

func logLine(_ message: String) {
    FileHandle.standardError.write(Data((message + "\n").utf8))
}

struct TranscribeError: Error, CustomStringConvertible {
    let description: String
    init(_ description: String) { self.description = description }
}
