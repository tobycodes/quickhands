// speechbench: transcribes wav files with Apple SpeechAnalyzer (macOS 26+), to compare engines by measurement.
// Same contract as transcriber/ given wav files, so the benchmark harness can call either.
import AVFoundation
import Foundation
import Speech

let usage = """
usage: speechbench [--vocab Claude,quickhands] file1.wav [file2.wav ...]
       speechbench --selftest
  stdout  one JSON object per file: {"file", "text", "confidence" 0..1, "ms" transcription wall time}
  stderr  {"load_ms": first model load} at start, {"peak_rss_mb": ...} at the end
"""

let options = parseArguments(CommandLine.arguments)

do {
    if options.selfTest {
        try await runSelfTest()
    } else {
        try await transcribeAll(options.files, vocabulary: options.vocabulary)
    }
    logLine(#"{"peak_rss_mb": \#(peakResidentMegabytes())}"#)
} catch {
    logLine("speechbench: \(error)")
    exit(1)
}

struct Options {
    var vocabulary: [String] = []
    var files: [String] = []
    var selfTest = false
}

struct Transcript: Encodable {
    let file: String
    let text: String
    let confidence: Double
    let ms: Int
}

func parseArguments(_ arguments: [String]) -> Options {
    var options = Options()
    var rest = arguments.dropFirst()

    while let argument = rest.popFirst() {
        switch argument {
        case "--vocab":
            guard let list = rest.popFirst() else { exitWithUsage() }
            options.vocabulary = list.split(separator: ",").map { $0.trimmingCharacters(in: .whitespaces) }
        case "--selftest":
            options.selfTest = true
        case let flag where flag.hasPrefix("-"):
            exitWithUsage()
        default:
            options.files.append(argument)
        }
    }

    if options.files.isEmpty && !options.selfTest { exitWithUsage() }
    return options
}

func exitWithUsage() -> Never {
    FileHandle.standardError.write(Data((usage + "\n").utf8))
    exit(2)
}

func transcribeAll(_ files: [String], vocabulary: [String]) async throws {
    let locale = try await englishLocale()
    let context = AnalysisContext()
    context.contextualStrings = [.general: vocabulary]

    let loadStarted = ContinuousClock.now
    try await loadModel(locale: locale)
    logLine(#"{"load_ms": \#(milliseconds(since: loadStarted))}"#)

    for file in files {
        let transcript = try await transcribe(file, locale: locale, context: context)
        print(try jsonLine(transcript))
        fflush(stdout)
    }
}

func englishLocale() async throws -> Locale {
    guard SpeechTranscriber.isAvailable else { throw BenchError("SpeechTranscriber is not available on this Mac") }
    guard let locale = await SpeechTranscriber.supportedLocale(equivalentTo: Locale(identifier: "en-US")) else {
        throw BenchError("SpeechTranscriber does not support en-US")
    }
    return locale
}

// Installs the on-device model if missing, then loads it into memory for the whole process.
func loadModel(locale: Locale) async throws {
    let transcriber = makeTranscriber(locale: locale)

    if let request = try await AssetInventory.assetInstallationRequest(supporting: [transcriber]) {
        try await request.downloadAndInstall()
    }

    let analyzer = makeAnalyzer(for: transcriber)
    try await analyzer.prepareToAnalyze(in: nil)
    await analyzer.cancelAndFinishNow()
}

// processLifetime keeps the model loaded between analyzers, so each file is a warm transcription.
func makeAnalyzer(for transcriber: SpeechTranscriber) -> SpeechAnalyzer {
    SpeechAnalyzer(modules: [transcriber],
                   options: .init(priority: .userInitiated, modelRetention: .processLifetime))
}

func makeTranscriber(locale: Locale) -> SpeechTranscriber {
    SpeechTranscriber(locale: locale, transcriptionOptions: [], reportingOptions: [],
                      attributeOptions: [.transcriptionConfidence])
}

// An analyzer finishes for good after one input, so each file gets a fresh transcriber and analyzer.
func transcribe(_ path: String, locale: Locale, context: AnalysisContext) async throws -> Transcript {
    let started = ContinuousClock.now
    let audioFile = try AVAudioFile(forReading: URL(fileURLWithPath: path))
    let transcriber = makeTranscriber(locale: locale)
    let analyzer = makeAnalyzer(for: transcriber)
    try await analyzer.setContext(context)

    let collected = Task {
        var text = AttributedString()
        for try await result in transcriber.results { text += result.text }
        return text
    }

    if let lastSample = try await analyzer.analyzeSequence(from: audioFile) {
        try await analyzer.finalizeAndFinish(through: lastSample)
    } else {
        await analyzer.cancelAndFinishNow()
    }
    let text = try await collected.value

    return Transcript(
        file: path,
        text: String(text.characters).trimmingCharacters(in: .whitespacesAndNewlines),
        confidence: meanConfidence(of: text),
        ms: milliseconds(since: started))
}

func meanConfidence(of text: AttributedString) -> Double {
    let confidences = text.runs.compactMap { $0.attributes[AttributeScopes.SpeechAttributes.ConfidenceAttribute.self] }
    guard !confidences.isEmpty else { return 0 }
    return confidences.reduce(0, +) / Double(confidences.count)
}

func runSelfTest() async throws {
    let clip = try makeSayClip("Claude, open a pull request for this branch.")
    defer { try? FileManager.default.removeItem(atPath: clip) }

    let locale = try await englishLocale()
    try await loadModel(locale: locale)
    let context = AnalysisContext()
    context.contextualStrings = [.general: ["Claude"]]
    let transcript = try await transcribe(clip, locale: locale, context: context)
    print(try jsonLine(transcript))

    guard transcript.text.lowercased().contains("branch") else {
        throw BenchError("selftest failed: expected \"branch\" in \(transcript.text.debugDescription)")
    }
    logLine("selftest ok")
}

// Speaks the text with `say` into a 16 kHz mono int16 wav in the temporary directory.
func makeSayClip(_ text: String) throws -> String {
    let path = NSTemporaryDirectory() + "speechbench-selftest-\(getpid()).wav"
    try runTool("/usr/bin/say", ["--file-format=WAVE", "--data-format=LEI16@16000", "-o", path, text])
    return path
}

func runTool(_ executable: String, _ arguments: [String]) throws {
    let process = Process()
    process.executableURL = URL(fileURLWithPath: executable)
    process.arguments = arguments
    try process.run()
    process.waitUntilExit()
    guard process.terminationStatus == 0 else { throw BenchError("\(executable) exited \(process.terminationStatus)") }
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

// ru_maxrss is in bytes on macOS. The SpeechAnalyzer model runs in a system process, not counted here.
func peakResidentMegabytes() -> Int {
    var usage = rusage()
    getrusage(RUSAGE_SELF, &usage)
    return Int(usage.ru_maxrss) / 1_048_576
}

func logLine(_ message: String) {
    FileHandle.standardError.write(Data((message + "\n").utf8))
}

struct BenchError: Error, CustomStringConvertible {
    let description: String
    init(_ description: String) { self.description = description }
}
