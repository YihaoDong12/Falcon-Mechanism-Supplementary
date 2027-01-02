const sections = [
  ["01", "Recordings"],
  ["02", "Reference"],
  ["03", "Mechanism"],
  ["04", "Synthesis"],
  ["05", "Results"],
  ["06", "CAD"],
  ["07", "Reproduce"],
];

function MediaCard({ title, kicker, src, poster }: { title: string; kicker: string; src: string; poster: string }) {
  return (
    <article className="media-card">
      <div className="media-frame">
        <video src={src} poster={poster} autoPlay muted loop playsInline />
        <span className="loop-pill"><i /> LOOP</span>
      </div>
      <div className="card-copy"><span>{kicker}</span><h3>{title}</h3></div>
    </article>
  );
}

function EvidenceFigure({ src, label, caption }: { src: string; label: string; caption: string }) {
  return <figure className="evidence-figure"><div className="figure-media"><img src={src} alt={caption} /></div><figcaption><b>{label}</b><span>{caption}</span></figcaption></figure>;
}

function DownloadItem({ href, label, title, meta }: { href: string; label: string; title: string; meta: string }) {
  return <a className="download-item" href={href} download><span>{label}</span><h3>{title}</h3><p>{meta}</p><b>Download ↓</b></a>;
}

export default function Home() {
  return (
    <main>
      <header className="topbar">
        <a className="brand" href="#top"><span>FW</span><b>FALCON / SYNTHESIS</b></a>
        <nav aria-label="Primary navigation">
          {sections.map(([n, en]) => <a key={n} href={`#s${n}`}><small>{n}</small>{en}</a>)}
        </nav>
        <a className="paper-link" href="data/code.zip" download>Code ↓</a>
      </header>

      <section className="hero" id="top">
        <div className="hero-ghost">FALCON</div>
        <div className="hero-copy">
          <p className="eyebrow">SUPPLEMENTARY MATERIALS · UPDATED 2 JAN 2027</p>
          <h1>Tolerance-Averaged Synthesis of Coupled Wrist–Wingtip Paths for a Three-Joint Falcon-Inspired Flapping-Wing Mechanism</h1>
          <p className="dek">Link lengths and periodic inputs of a three-joint flapping-wing linkage are selected together so that the wrist and the wingtip follow two different spatial paths. The paths were reconstructed from two video recordings of falcons. Link-length deviations, drive loads, the angles between all adjacent links and the distances between crossing links are included in the search.</p>
          <div className="authors">Yihao Dong · Vladimir Parezanovic · Yusra Abdulrahman<br/><span>Khalifa University · Aerospace Engineering</span></div>
        </div>
        <div className="hero-media">
          <video src="media/web/mechanism-fh.mp4" poster="media/web/mechanism-fh.jpg" autoPlay muted loop playsInline controls />
          <div className="hero-tag"><span>SYNTHESIZED DESIGN</span><b>Folding-hand mechanism over one wingbeat</b></div>
        </div>
      </section>

      <section className="paper-strip result-strip">
        <b>29.38 mm</b><p>Wingtip RMSE</p><b>30.40 mm</b><p>Wrist RMSE</p><b>99 N</b><p>Peak length-drive force at 5 Hz</p><b>707 mm</b><p>Wing length</p>
      </section>

      <section className="chapter" id="s01">
        <div className="section-head"><p>01 — RECORDINGS</p><h2>Falcon recordings and landmark tracking</h2><span>猎鹰录像与关键点跟踪</span></div>
        <div className="split-media">
          <MediaCard kicker="REAR VIEW" title="Flight after release" src="media/web/flight-rear.mp4" poster="media/web/flight-rear.jpg" />
          <MediaCard kicker="LATERAL VIEW" title="Slow-motion export" src="media/web/flight-side.mp4" poster="media/web/flight-side.jpg" />
          <MediaCard kicker="REAR VIEW" title="Tracked landmarks" src="media/web/dlc-rear.mp4" poster="media/web/dlc-rear.jpg" />
          <MediaCard kicker="LATERAL VIEW" title="Tracked landmarks" src="media/web/dlc-side.mp4" poster="media/web/dlc-side.jpg" />
        </div>
        <p className="method-note">The two views show different falcons in separate flights. Both views show the right wing. The transmitter on the light-plumaged falcon was fitted by its owner to locate the bird and is unrelated to this study. The videos are shown in slow motion and are not time-calibrated.</p>
      </section>

      <section className="chapter" id="s02">
        <div className="section-head"><p>02 — REFERENCE PATHS</p><h2>Wrist and wingtip paths</h2><span>腕部与翼尖参考轨迹</span></div>
        <div className="figure-stack">
          <EvidenceFigure src="media/fig/recordings.jpg" label="REGISTRATION" caption="Recordings, landmark tracking and registration of the two views by wingbeat phase" />
          <EvidenceFigure src="media/fig/deeplabcut_reconstructed_trajectories.jpg" label="REFERENCE" caption="Reference wrist and wingtip paths, scaled to a wing length of 707 mm" />
        </div>
      </section>

      <section className="chapter" id="s03">
        <div className="section-head"><p>03 — MECHANISM</p><h2>Topology and folding hand</h2><span>机构组成与折叠驱动</span></div>
        <EvidenceFigure src="media/fig/mechanism.jpg" label="TOPOLOGY" caption="Three-joint mechanism, wrist links with hinges at two heights, and hand with three finger rods" />
        <div className="mechanism-notes">
          <div><b>FH</b><h3>Folding hand</h3><p>Two parallel layers of the hand are hinged at different heights to the links K–M and L–N. The relative motion of the hinges spreads the finger rods and folds the hand cyclically without an additional rod or actuator.</p></div>
          <div><b>CF</b><h3>Constant fold</h3><p>Reference mechanism with the same links, variables and inputs, in which both hinges are locked at an optimized angle.</p></div>
          <div><b>50</b><h3>Design variables</h3><p>Link dimensions, the path of the input point, two periodic link lengths and the position of the shoulder. The reference paths keep their orientation and scale relative to the body.</p></div>
        </div>
      </section>

      <section className="chapter optimization" id="s04">
        <div className="section-head"><p>04 — SYNTHESIS</p><h2>Two-stage search</h2><span>两阶段综合</span></div>
        <div className="figure-stack">
          <EvidenceFigure src="media/fig/workflow.jpg" label="PROCEDURE" caption="Global sampling with an iterated CMA-ES, followed by minimization of the error averaged over link-length deviations of ±0.1 mm" />
          <EvidenceFigure src="media/fig/algorithms.jpg" label="SEARCH" caption="Comparison of search algorithms, global and local phases, and local optima" />
          <EvidenceFigure src="media/fig/formulation.jpg" label="FORMULATION" caption="Influence of the score settings, the design sequence, the search domain, transmission angles and camera distance" />
        </div>
      </section>

      <section className="chapter" id="s05">
        <div className="section-head"><p>05 — RESULTS</p><h2>Generated motion and drive loads</h2><span>运动结果与驱动载荷</span></div>
        <div className="download-grid">
          <div className="download-item"><span>FH · SELECTED DESIGN</span><h3>29.38 / 30.40 mm</h3><p>Wingtip and wrist RMSE. Peak length-drive force 99 N and torque 7.9 N m at 5 Hz.</p></div>
          <div className="download-item"><span>FH-L6 · THIRD LENGTH INPUT</span><h3>19.39 / 21.20 mm</h3><p>Wingtip and wrist RMSE with a periodic forearm bar. Peak length-drive force 99 N and torque 7.9 N m at 5 Hz.</p></div>
          <div className="download-item"><span>FH-U · WITHOUT LOAD LIMITS</span><h3>26.74 / 28.36 mm</h3><p>Wingtip and wrist RMSE. Peak length-drive force 288 N and torque 44.8 N m at 5 Hz.</p></div>
          <div className="download-item"><span>CF · CONSTANT FOLD</span><h3>56.48 / 56.84 mm</h3><p>Wingtip and wrist RMSE. Peak length-drive force 99 N and torque 7.9 N m at 5 Hz.</p></div>
        </div>
        <div className="figure-stack" style={{ marginTop: 18 }}>
          <EvidenceFigure src="media/fig/paths.jpg" label="PATHS" caption="Generated and reference paths of the selected designs" />
          <EvidenceFigure src="media/fig/errors.jpg" label="ACCURACY" caption="Position error, error components and radius of curvature" />
          <EvidenceFigure src="media/fig/postures.jpg" label="WINGBEAT" caption="Recorded wingbeat and motion of the FH design" />
          <EvidenceFigure src="media/fig/angles.jpg" label="ANGLE LIMITS" caption="Angles between links of adjacent loops with limits on the loop angles only and with all limits; all angles of the FH design stay below 180°" />
          <EvidenceFigure src="media/fig/drive_limit.jpg" label="DRIVE LOADS" caption="Origin and limitation of the drive forces" />
          <EvidenceFigure src="media/fig/tolerance.jpg" label="TOLERANCE" caption="Effect of random link-length deviations" />
          <EvidenceFigure src="media/fig/inputs.jpg" label="INPUTS" caption="Periodic input sets, strokes and harmonics" />
          <EvidenceFigure src="media/fig/kinematics.jpg" label="KINEMATICS" caption="Inputs and joint motions" />
          <EvidenceFigure src="media/fig/uncertainty.jpg" label="SENSITIVITY" caption="Uncertainty of the reference, phase resolution and sensitivity of the link lengths" />
        </div>
      </section>

      <section className="chapter" id="s06">
        <div className="section-head"><p>06 — CAD MODEL</p><h2>Construction and drive requirements</h2><span>三维模型与驱动需求</span></div>
        <EvidenceFigure src="media/fig/prototype.jpg" label="CAD" caption="Single-wing demonstrator with details of the drive and the wrist, and load curves of the synthesized designs" />
        <p className="method-note">The CAD model has the synthesized dimensions of the FH design and shows that the mechanism can be manufactured. No interference between the parts was found at 72 phases of the wingbeat. No hardware has been tested.</p>
      </section>

      <section className="chapter reproducibility" id="s07">
        <div className="section-head"><p>07 — REPRODUCIBILITY</p><h2>Code and data</h2><span>代码与数据</span></div>
        <div className="repro-intro"><p>The archive contains the closure model in Python and C, the search programs with all commands and seeds, the results of all searches, and the programs that generate the figures and tables. The script update.py recomputes the reported values.</p></div>
        <div className="download-grid">
          <DownloadItem href="data/code.zip" label="ZIP · CODE" title="Model, search and analysis" meta="Python 3 with numpy, scipy, matplotlib and pandas, and gcc with OpenMP" />
          <DownloadItem href="data/summary.csv" label="CSV · RESULTS" title="Accuracy and drive loads" meta="RMSE, error under link-length deviations, forces and torque of FH, FH-U, CF and FH-L6" />
          <DownloadItem href="data/design_variables.csv" label="CSV · DESIGNS" title="Design variables and bounds" meta="Lengths in mm, angles in rad" />
          <DownloadItem href="data/trajectories.csv" label="CSV · PATHS" title="Reference and generated paths" meta="76 corresponding points along the paths of each design, in mm" />
          <DownloadItem href="data/reference_paths.csv" label="CSV · REFERENCE" title="Length-normalized reference" meta="Wrist and wingtip paths before the pose is applied" />
        </div>
        <p className="archive-note"><b>Scope.</b> The reference is a mean wingbeat pattern reconstructed from two recordings in a body-fixed frame. The results cover the kinematics and the inertial and gravitational drive loads. Aerodynamic loads and hardware tests are not part of this material.</p>
        <p className="archive-note"><b>Previous version.</b> This page replaces the material published in 2026. The mechanism, the search and all numerical results have been revised. The earlier files remain in the history of the repository.</p>
      </section>

      <footer><div className="brand"><span>FW</span><b>FALCON / SYNTHESIS</b></div><p>Khalifa University · 2026</p><a href="#top">BACK TO TOP ↑</a></footer>
    </main>
  );
}
