// OccBench: runs the front-camera occupancy model on bundled nuScenes frames and shows per-stage latency.
// Launch arguments (for unattended runs from a Mac):  --autorun  [--units ane|all|gpu|cpu|sweep]  [--iterations N]
import SwiftUI

@main
struct OccBenchApp: App {
    var body: some Scene {
        WindowGroup { ContentView() }
    }
}
