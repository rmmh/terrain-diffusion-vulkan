// Compiles MSL files with the Metal framework at runtime (what MoltenVK does) and prints each compute pipeline's
// limits. Used by spirv_to_msl.sh when Xcode's offline compiler (xcrun metal) isn't installed; needs only the
// Command Line Tools:  swiftc -O -o mslcheck tools/apple/mslcheck.swift && ./mslcheck out/*.metal
import Metal
import Foundation
let dev = MTLCreateSystemDefaultDevice()!
print("device: \(dev.name)")
var failed = false
let opts = MTLCompileOptions(); opts.languageVersion = .version3_0
for path in CommandLine.arguments.dropFirst() {
  let n = (path as NSString).lastPathComponent
  do {
    let src = try String(contentsOfFile: path, encoding: .utf8)
    let lib = try dev.makeLibrary(source: src, options: opts)
    for fn in lib.functionNames {
      let p = try dev.makeComputePipelineState(function: lib.makeFunction(name: fn)!)
      print(String(format: "%-26@ ok  maxThreads=%4d  simdWidth=%d  staticTGmem=%d", n as NSString, p.maxTotalThreadsPerThreadgroup, p.threadExecutionWidth, p.staticThreadgroupMemoryLength))
    }
  } catch { print("\(n) FAIL \(error)"); failed = true }
}
exit(failed ? 1 : 0)
