// swift-tools-version: 6.0
import PackageDescription

// FluidAudio is pinned to a main-branch commit because no tagged release has Parakeet Ultra yet (v0.9.1 predates it).
let package = Package(
    name: "quickhands-transcribe",
    platforms: [.macOS(.v14)],
    dependencies: [
        .package(url: "https://github.com/FluidInference/FluidAudio.git",
                 revision: "7e73ea3099706a21cf06e478c4440d1e9cdd0830"),
    ],
    targets: [
        .executableTarget(
            name: "quickhands-transcribe",
            dependencies: [.product(name: "FluidAudio", package: "FluidAudio")],
            swiftSettings: [.swiftLanguageMode(.v5)]
        ),
    ]
)
