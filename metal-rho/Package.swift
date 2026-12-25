// swift-tools-version:5.9
import PackageDescription

let package = Package(
    name: "metal-rho",
    platforms: [.macOS(.v13)],
    targets: [
        .target(
            name: "MetalRhoCore",
            path: "Sources/MetalRhoCore"
        ),
        .executableTarget(
            name: "metal-rho",
            dependencies: ["MetalRhoCore"],
            path: "Sources/metal-rho",
            resources: [.copy("Kernel.metal"), .copy("Kernel.metallib"),
                        .copy("SmallKernel.metal"), .copy("SmallKernel.metallib")]
        ),
        .testTarget(
            name: "MetalRhoCoreTests",
            dependencies: ["MetalRhoCore"],
            path: "Tests/MetalRhoCoreTests"
        ),
    ]
)
