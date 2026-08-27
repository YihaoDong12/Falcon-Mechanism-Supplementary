"use client";

import { useEffect, useRef, useState } from "react";

const sections = [
  ["01", "Flight", "飞行观测"],
  ["02", "Reconstruction", "轨迹重建"],
  ["03", "Mechanism", "机构模型"],
  ["04", "Optimization", "优化过程"],
  ["05", "Result", "最终结果"],
  ["06", "Paper", "完整论文"],
  ["07", "Reproduce", "复现材料"],
];

function useCsv(path: string) {
  const [rows, setRows] = useState<Record<string, string>[]>([]);
  useEffect(() => {
    fetch(path)
      .then((r) => r.text())
      .then((text) => {
        const [head, ...lines] = text.trim().split(/\r?\n/);
        const keys = head.split(",");
        setRows(lines.map((line) => Object.fromEntries(line.split(",").map((v, i) => [keys[i], v]))));
      });
  }, [path]);
  return rows;
}

function AnimatedCurve({ mode }: { mode: "trajectory" | "convergence" | "parameters" | "partition" }) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const convergence = useCsv("data/convergence.csv");
  const periodic = useCsv("data/periodic-curves.csv");
  const splits = useCsv("data/split-history.csv");
  const targets = useCsv("data/target-curves.csv");

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    let raf = 0;
    let start = performance.now();

    const draw = (now: number) => {
      const dpr = window.devicePixelRatio || 1;
      const rect = canvas.getBoundingClientRect();
      if (canvas.width !== rect.width * dpr || canvas.height !== rect.height * dpr) {
        canvas.width = rect.width * dpr;
        canvas.height = rect.height * dpr;
      }
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      const w = rect.width, h = rect.height;
      ctx.clearRect(0, 0, w, h);
      ctx.fillStyle = "#ffffff";
      ctx.fillRect(0, 0, w, h);
      ctx.strokeStyle = "rgba(31,41,51,.1)";
      ctx.lineWidth = 1;
      for (let i = 1; i < 6; i++) {
        ctx.beginPath(); ctx.moveTo(42, (h - 45) * i / 6 + 8); ctx.lineTo(w - 18, (h - 45) * i / 6 + 8); ctx.stroke();
      }
      const progress = ((now - start) % 7000) / 7000;
      const plot = (values: number[], color: string, width = 2.5, limit = progress) => {
        if (values.length < 2) return;
        const clean = values.filter(Number.isFinite);
        const min = Math.min(...clean), max = Math.max(...clean);
        const n = Math.max(2, Math.floor(values.length * limit));
        ctx.strokeStyle = color; ctx.lineWidth = width; ctx.beginPath();
        for (let i = 0; i < n; i++) {
          const x = 42 + (w - 64) * i / Math.max(1, values.length - 1);
          const y = h - 28 - (h - 58) * ((values[i] - min) / Math.max(1e-9, max - min));
          i ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
        }
        ctx.stroke();
      };

      if (mode === "trajectory") {
        const points = targets;
        const n = Math.max(2, Math.floor(points.length * progress));
        const drawLoop = (tip: boolean, color: string) => {
          const xKey = tip ? "tip_x_mm" : "wrist_x_mm";
          const zKey = tip ? "tip_z_mm" : "wrist_z_mm";
          const allX = points.flatMap((r) => [Number(r.wrist_x_mm), Number(r.tip_x_mm)]).filter(Number.isFinite);
          const allZ = points.flatMap((r) => [Number(r.wrist_z_mm), Number(r.tip_z_mm)]).filter(Number.isFinite);
          if (!allX.length || !allZ.length) return;
          const minX = Math.min(...allX), maxX = Math.max(...allX), minZ = Math.min(...allZ), maxZ = Math.max(...allZ);
          ctx.strokeStyle = color; ctx.lineWidth = tip ? 4 : 3; ctx.beginPath();
          for (let i = 0; i < n; i++) {
            const x = 42 + (w - 64) * (Number(points[i][xKey]) - minX) / Math.max(1e-9, maxX - minX);
            const y = h - 28 - (h - 58) * (Number(points[i][zKey]) - minZ) / Math.max(1e-9, maxZ - minZ);
            i ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
          }
          ctx.stroke();
        };
        drawLoop(true, "#E64B35"); drawLoop(false, "#3C5488");
        ctx.fillStyle = "#1F2933"; ctx.font = "600 14px Arial"; ctx.fillText(`PHASE  ${(progress * 360).toFixed(0).padStart(3, "0")}°`, 18, 24);
      } else if (mode === "convergence") {
        const values = convergence.filter((r) => r.phase === "primary").map((r) => Number(r.score));
        plot(values.length ? values : [610, 420, 270, 180, 130, 105, 92, 84, 81], "#3C5488", 3);
        ctx.fillStyle = "#1F2933"; ctx.font = "600 14px Arial"; ctx.fillText("BEST OBJECTIVE · EVALUATIONS →", 18, 24);
      } else if (mode === "parameters") {
        const keys = ["L3_mm", "L8_mm", "L32_mm", "B_y_mm"];
        const colors = ["#3C5488", "#E64B35", "#00A087", "#4DBBD5"];
        keys.forEach((key, i) => plot(periodic.map((r) => Number(r[key])), colors[i], 2.4, progress));
        ctx.fillStyle = "#1F2933"; ctx.font = "600 14px Arial"; ctx.fillText("PERIODIC DESIGN VARIABLES · PHASE →", 18, 24);
      } else {
        const rounds = splits.map((r) => Number(r.round)).filter(Number.isFinite);
        const maxRound = Math.max(1, ...rounds);
        const bars = Array.from({ length: maxRound + 1 }, (_, round) => rounds.filter((v) => v <= round).length + 1);
        const shown = Math.max(1, Math.floor(bars.length * progress));
        const max = Math.max(...bars);
        bars.slice(0, shown).forEach((v, i) => {
          const bw = (w - 65) / bars.length;
          ctx.fillStyle = i === shown - 1 ? "#E64B35" : "#3C5488";
          ctx.fillRect(42 + i * bw, h - 28 - (h - 60) * v / max, Math.max(2, bw - 2), (h - 60) * v / max);
        });
        ctx.fillStyle = "#1F2933"; ctx.font = "600 14px Arial"; ctx.fillText(`SENSITIVITY PARTITIONS · ROUND ${shown - 1}`, 18, 24);
      }
      raf = requestAnimationFrame(draw);
    };
    raf = requestAnimationFrame(draw);
    return () => cancelAnimationFrame(raf);
  }, [mode, convergence, periodic, splits, targets]);

  return <canvas ref={canvasRef} className="data-canvas" aria-label={`${mode} animated data visualization`} />;
}

function MediaCard({ title, kicker, src, poster, playbackRate = 1, children }: { title: string; kicker: string; src?: string; poster?: string; playbackRate?: number; children?: React.ReactNode }) {
  return (
    <article className="media-card">
      <div className="media-frame">
        {src ? <video src={src} poster={poster} autoPlay muted loop playsInline controls={false} onLoadedMetadata={(event) => { event.currentTarget.playbackRate = playbackRate; }} /> : children}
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
  const [paperOpen, setPaperOpen] = useState(false);

  return (
    <main>
      <header className="topbar">
        <a className="brand" href="#top"><span>FW</span><b>FALCON / SYNTHESIS</b></a>
        <nav aria-label="Primary navigation">
          {sections.map(([n, en]) => <a key={n} href={`#s${n}`}><small>{n}</small>{en}</a>)}
        </nav>
        <a className="paper-link" href="media/manuscript.pdf" target="_blank">Paper ↗</a>
      </header>

      <section className="hero" id="top">
        <div className="hero-ghost">FALCON</div>
        <div className="hero-copy">
          <p className="eyebrow">SUPPLEMENTARY MATERIALS · JCDE · UPDATED 27 AUG 2026</p>
          <h1><em>Coupled Wrist–Wingtip</em><br/>Path Synthesis for a Three-Joint<br/>Falcon-Inspired Flapping-Wing<br/>Mechanism</h1>
          <p className="dek">This record links a body-referenced cross-view path pair to geometric synthesis of a multi-loop flapping mechanism. A 54-variable bounded search combines sensitivity partitioning, regional CMA-ES, and SQP refinement; deterministic replay verifies the selected mechanism, while a periodic-L6 extension tests one additional transmission freedom.</p>
          <div className="authors">Yihao Dong · Vladimir Parezanovic · Yusra Abdulrahman<br/><span>Khalifa University · Aerospace Engineering</span></div>
        </div>
        <div className="hero-media">
          <video src="media/web/flight-side.mp4" poster="media/web/flight-side.jpg" autoPlay muted loop playsInline controls />
          <div className="hero-tag"><span>FIELD RECORDING · SLOW MOTION</span><b>High-speed lateral flight</b></div>
        </div>
        <a href="#s01" className="scroll-cue">SCROLL TO EXPLORE <span>↓</span></a>
      </section>

      <section className="paper-strip result-strip">
        <b>4,669,502</b><p>Candidate mechanisms evaluated</p><b>1,149,359</b><p>Passed all sampled phases · 24.61%</p><b>45.49</b><p>Verified-event coupled RMSE · mm</p><b>39.32</b><p>L6 coupled RMSE · mm · −13.56%</p>
      </section>

      <section className="chapter" id="s01">
        <div className="section-head"><p>01 — OBSERVATION</p><h2>Source flight recordings</h2><span>猎隼飞行原始记录</span></div>
        <div className="split-media single-media">
          <MediaCard kicker="CAMERA A · REAR" title="Rear take-off sequence" src="media/web/flight-rear.mp4" poster="media/web/flight-rear.jpg" />
        </div>
        <p className="chapter-note">The rear take-off sequence complements the lateral slow-motion record above, exposing sweep, extension, and distal-wing motion from a second projection.</p>
      </section>

      <section className="chapter ink" id="s02">
        <div className="section-head light"><p>02 — DESIGN REFERENCE</p><h2>Construction of an effective cross-view design reference</h2><span>参考点矫正与跨视角设计参考</span></div>
        <div className="split-media dlc-pair">
          <MediaCard kicker="DLC / CAMERA A · FRONT" title="Front-view marker tracking" src="media/web/dlc-front.mp4" poster="media/web/dlc-front.jpg" />
          <MediaCard kicker="DLC / CAMERA B · SIDE" title="Side-view marker tracking" src="media/web/dlc-side.mp4" poster="media/web/dlc-side.jpg" playbackRate={0.2} />
        </div>
        <div className="curve-grid">
          <div className="curve-copy"><span>BODY-REFERENCED CROSS-VIEW CONSTRUCTION</span><h3>Wrist and wingtip observations define a reproducible geometric path pair.</h3><p>Three body landmarks define a framewise reference in two unsynchronized views. Target and generated endpoint pairs are compared after independent coupled arc-length reparameterization because the rigid model omits elastic, aerodynamic, and timing effects. The result is a pseudo-three-dimensional design target, not calibrated stereo motion or a physical-time trajectory. The 0.11-wing-length anatomical correction remains a regularization magnitude rather than reconstruction accuracy.</p></div>
          <div className="trajectory-views">
            <MediaCard kicker="ORTHOGRAPHIC / X–Z" title="Front view" src="media/web/trajectory-front.mp4?v=3" poster="media/web/trajectory-front.jpg?v=3" />
            <MediaCard kicker="ORTHOGRAPHIC / Y–Z" title="Side view" src="media/web/trajectory-side.mp4?v=3" poster="media/web/trajectory-side.jpg?v=3" />
            <MediaCard kicker="ORTHOGRAPHIC / X–Y" title="Top view" src="media/web/trajectory-top.mp4?v=3" poster="media/web/trajectory-top.jpg?v=3" />
            <MediaCard kicker="ORTHOGRAPHIC / X–Y–Z" title="Effective pseudo-3D view" src="media/web/trajectory-oblique.mp4?v=3" poster="media/web/trajectory-oblique.jpg?v=3" />
          </div>
        </div>
      </section>

      <section className="chapter" id="s03">
        <div className="section-head"><p>03 — ANALYTICAL MODEL</p><h2>Analytical mechanism and kinematics</h2><span>机构组成与多视角运动</span></div>
        <EvidenceFigure src="media/mechanism.png" label="ANALYTICAL TOPOLOGY" caption="Three-joint, five-DOF mechanism with four sequential planar closures embedded in three dimensions" />
        <div className="mechanism-notes">
          <div><b>I</b><h3>Root drive</h3><p>Periodic shoulder-root input initiates the closed-loop transmission.</p></div>
          <div><b>II–VI</b><h3>Linked closure</h3><p>Four prescribed-branch planar loops coordinate the elbow and wrist assemblies.</p></div>
          <div><b>54D</b><h3>Coupled synthesis</h3><p>Static geometry, periodic Point-B and link inputs, and one common target pose are optimized together.</p></div>
        </div>
      </section>

      <section className="chapter optimization" id="s04">
        <div className="section-head"><p>04 — SEARCH PROCESS</p><h2>Optimization history and convergence</h2><span>目标函数、自变量与分区演化</span></div>
        <div className="figure-media framework-frame"><img src="media/optimization-framework.png" alt="Sensitivity-partitioned CMA-ES and SQP optimization framework" /></div>
        <div className="optimization-film">
          <video src="media/web/optimization-convergence.mp4" poster="media/web/optimization-convergence.jpg" autoPlay muted loop playsInline controls preload="metadata" />
          <div><span>60-SECOND ITERATION RECORD</span><h3>PCA exploration and CMA-ES convergence</h3><p>The animation separates tested candidates from accepted improvements and uses fixed PCA axes throughout the 54-dimensional search record.</p></div>
        </div>
        <div className="optimization-film variables-film">
          <div><span>54-VARIABLE EVOLUTION</span><h3>Design variables mapped to mechanism response</h3><p>All design variables evolve with the accepted search history while the synchronized top view reports their kinematic consequence.</p></div>
          <video src="media/web/design-variables-v3.mp4" poster="media/web/design-variables-v3.jpg" autoPlay muted loop playsInline controls preload="metadata" />
        </div>
        <div className="optimization-stats">
          <div><b>34.84%</b><span>Main CMA-ES evaluations feasible</span></div><div><b>16.90%</b><span>Backtracking evaluations feasible</span></div><div><b>84.99%</b><span>Split probes feasible</span></div><div><b>98.64%</b><span>Internal SQP evaluations feasible</span></div>
        </div>
        <p className="method-note"><b>Method note.</b> The 12.00-hour search evaluated 4,669,502 candidate mechanisms. A total of 1,149,359 passed every sampled-phase kinematic check and 3,520,143 were rejected, giving an overall numerical feasibility rate of 24.61%. The stage-specific rates above use different denominators and cannot be averaged to recover that overall rate. Accepted SQP refinements accumulated 114.84 mm of call-level reduction across distinct regional starting points; this is a sum of local corrections rather than a single reduction from the final score. The record documents convergence, not optimizer superiority or global optimality.</p>
      </section>

      <section className="chapter result" id="s05">
        <div className="section-head light"><p>05 — SYNTHESIZED MOTION</p><h2>Replayed kinematic comparison and periodic-L6 extension</h2><span>候选解重放与扩展结果</span></div>
        <div className="result-stage">
          <video src="media/web/optimized-mechanism.mp4" poster="media/web/optimized-mechanism.jpg" autoPlay muted loop playsInline controls preload="metadata" />
          <div className="result-caption"><span>VERIFIED ARCHIVED EVENT · 12-HOUR RUN</span><h3>Generated wrist and wingtip paths versus the fixed design reference</h3><p>The lowest archived candidate was found at evaluation 1,074,004 during SQP refinement in round 18. Independent replay against the frozen model and target reproduced the reported metrics without a bound violation. The evidence is event-level: the missing terminal launcher state prevents a claim of terminal optimality.</p><dl><div><dt>Tip RMSE</dt><dd>45.43 mm</dd></div><div><dt>Wrist RMSE</dt><dd>45.56 mm</dd></div><div><dt>Coupled RMSE</dt><dd>45.49 mm</dd></div><div><dt>Replay difference</dt><dd>≤ 6.82 × 10⁻¹³</dd></div></dl></div>
        </div>
        <p className="method-note"><b>Shared-registration ablation.</b> Fixing the six common target-pose variables and reoptimizing the remaining coordinates with CMA-ES and auxiliary PSO left both fixed-pose searches above the registered baseline. Their similar error range associates the loss with removal of the shared body-frame correction rather than with the choice of global search method.</p>
        <div className="extension-result">
          <div className="extension-summary"><div><span>DIAGNOSTIC PERIODIC-L6 EXTENSION</span><h3>One additional transmission freedom enlarges the reachable paired-path envelope.</h3><p>Five candidate links were screened under equal computational budgets and produced similar lowest single-run scores. L6 was retained as the operational candidate and reoptimized jointly with all original coordinates. Coupled RMSE decreased from 45.49 to 39.32 mm, although wrist-plane mismatch increased from 53.06° to 80.38°. The lower pointwise distance therefore belongs to the enlarged design space and cannot be assigned to L6 alone or interpreted as a realizable actuator.</p></div><dl><div><dt>Tip / Wrist RMSE</dt><dd>39.04 / 39.60 mm</dd></div><div><dt>Coupled RMSE</dt><dd>39.32 mm</dd></div><div><dt>Reduction</dt><dd>6.17 mm · 13.56%</dd></div><div><dt>L6 peak-to-peak stroke</dt><dd>0.85 mm</dd></div></dl></div>
          <div className="extension-media-grid">
            <figure><video src="media/web/l6-curves-evolution.mp4" poster="media/web/l6-curves-evolution.jpg" autoPlay muted loop playsInline controls preload="metadata"/><figcaption><b>TIME-RESOLVED EVIDENCE</b><span>Equal-budget link screening, formal-objective descent, phase-resolved endpoint mismatch, and the optimized periodic L6 law unfold from the archived records.</span></figcaption></figure>
            <figure><video src="media/web/l6-mechanism-three-view.mp4" poster="media/web/l6-mechanism-three-view.jpg" autoPlay muted loop playsInline controls preload="metadata"/><figcaption><b>THREE-VIEW MECHANISM REPLAY</b><span>Front, side, and top views show the periodic-L6 mechanism together with phase-matched target and generated wrist and wingtip paths.</span></figcaption></figure>
          </div>
        </div>
      </section>

      <section className="chapter paper" id="s06">
        <div className="section-head"><p>06 — ARTICLE</p><h2>Manuscript and appendices</h2><span>全文、摘要与章节</span></div>
        <div className="abstract-grid">
          <div><span>SUMMARY · UPDATED MANUSCRIPT</span><p>Compact flapping-wing linkages must generate distinct wrist and wingtip paths through shared geometry, yet fixed rotary transmissions provide limited control over their relative motion. The updated paper formulates this requirement as coupled geometric path synthesis for a multi-loop falcon-inspired mechanism. A body-referenced pseudo-three-dimensional target is compared with generated endpoint pairs after independent coupled arc-length reparameterization. The 54-variable bounded search combines sensitivity partitioning, regional CMA-ES, and SQP refinement. Deterministic replay gives wingtip and wrist RMSEs of 45.43 and 45.56 mm. Joint reoptimization with a diagnostic periodic-L6 law reduces geometric mismatch without isolating an L6 effect. Biological calibration, dynamics, and hardware validation remain future tasks.</p></div>
          <ol>{["Introduction", "Problem formulation and research framework", "Construction of an effective cross-view design reference", "Sensitivity-partitioned CMA-ES–SQP search", "Results and discussion", "Conclusions and outlook", "Replication of results", "Appendices: analytical reconstruction and optimization domain"].map((x, i) => <li key={x}><b>{String(i + 1).padStart(2, "0")}</b>{x}</li>)}</ol>
        </div>
        <div className="paper-actions"><button onClick={() => setPaperOpen(!paperOpen)}>{paperOpen ? "Close embedded paper" : "Open paper in this window"}</button><a href="media/manuscript.pdf" download>Download PDF ↓</a></div>
        {paperOpen && <iframe className="pdf-frame" src="media/manuscript.pdf" title="Complete research paper" />}
      </section>

      <section className="chapter reproducibility" id="s07">
        <div className="section-head"><p>07 — REPRODUCIBILITY</p><h2>Code and data availability</h2><span>代码、原始数据与验证记录</span></div>
        <div className="repro-intro"><p>The primary manuscript claim is event-level reproducibility. The root archive contains the analytical model, hash-verified source workbook, initialized target, 54-variable contract, verified event vector, same-phase residuals, bounds, histories, and figure source data. The independent cold-start study is retained separately and is not substituted for the original run record.</p><a href="reproducibility/README.md" target="_blank">Read archive guide ↗</a></div>
        <div className="download-grid">
          <DownloadItem href="reproducibility/model/fourbar3d_python.py" label="PYTHON · MODEL" title="Analytical closed-loop mechanism" meta="Three-dimensional sequential mechanism solver" />
          <DownloadItem href="reproducibility/model/fourbar_optimization.py" label="PYTHON · OPTIMIZATION" title="Optimization problem definition" meta="Bounds, feasibility contract, and paired objective" />
          <DownloadItem href="reproducibility/data/optimization_input.json" label="JSON · CONTRACT" title="Frozen 54-variable input" meta="Strict initialized equal-arc optimization contract" />
          <DownloadItem href="reproducibility/data/target_source_workbook.xlsx" label="XLSX · RAW SOURCE" title="Target source workbook" meta="Reconstruction source with initialization record" />
          <DownloadItem href="reproducibility/data/final_variables_and_bounds.csv" label="CSV · RESULT" title="Final variables and bounds" meta="Replayed event vector with engineering limits" />
          <DownloadItem href="reproducibility/data/inverse_rotated_strict_trajectories.csv" label="CSV · TRAJECTORIES" title="Normalized-phase endpoint trajectories" meta="Generated and design-reference wrist / wingtip coordinates" />
          <DownloadItem href="reproducibility/data/cma_generations.csv" label="CSV · HISTORY" title="CMA-ES generation record" meta="Archived generation-level candidate and incumbent statistics" />
          <DownloadItem href="reproducibility/data/partition_splits.csv" label="CSV · PARTITIONS" title="Sensitivity split history" meta="Resolved regional split decisions" />
          <DownloadItem href="reproducibility/data/slsqp_calls.csv" label="CSV · LOCAL SEARCH" title="Accepted SQP calls" meta="Event-level local refinement history" />
        </div>
        <div className="repro-subhead"><span>HISTORICAL INDEPENDENT 12-HOUR COLD START</span><h3>Earlier same-regime package retained for provenance</h3></div>
        <div className="download-grid extension-downloads">
          <DownloadItem href="reproducibility/cold_start_12h_seed20260888/run_cold_start_12h.ps1" label="POWERSHELL · LAUNCHER" title="No-anchor 12-hour launcher" meta="Seed 20260888, 720 minutes, eight workers, and no start checkpoint" />
          <DownloadItem href="reproducibility/cold_start_12h_seed20260888/report/original_model_12h_reproducibility_report_zh.pdf" label="PDF · REPORT" title="Independent reproduction report" meta="Chinese methods, results, comparison, limitations, and audit record" />
          <DownloadItem href="reproducibility/cold_start_12h_seed20260888/qa/machine_readable_qa.json" label="JSON · QA" title="Machine-readable QA" meta="Process, replay, bounds, figures, video, report, and visual checks" />
          <DownloadItem href="reproducibility/cold_start_12h_seed20260888/sha256_manifest.json" label="JSON · HASHES" title="Complete SHA-256 manifest" meta="Integrity inventory for the delivered reproduction package" />
        </div>
        <div className="repro-subhead"><span>PERIODIC-L6 EXTENSION</span><h3>Code and source data for the enlarged design space</h3></div>
        <div className="download-grid extension-downloads">
          <DownloadItem href="reproducibility/l6_extension/model/fourbar_optimization.py" label="PYTHON · EXTENDED MODEL" title="Periodic-link optimization model" meta="L6 Fourier law, bounds, feasibility, and paired objective" />
          <DownloadItem href="reproducibility/l6_extension/input/optimization_input.json" label="JSON · EXTENDED CONTRACT" title="Periodic-L6 input contract" meta="Frozen configuration used for link screening and reoptimization" />
          <DownloadItem href="reproducibility/l6_extension/results/best_event.json" label="JSON · EXTENDED RESULT" title="Lowest-observed L6 candidate" meta="Completed-run design vector and final metrics" />
          <DownloadItem href="reproducibility/l6_extension/results/phasewise_replay.csv" label="CSV · PHASEWISE REPLAY" title="Extended trajectory replay" meta="Design-reference and generated endpoints with phase-resolved distances" />
          <DownloadItem href="reproducibility/l6_extension/results/link_screening_comparison.csv" label="CSV · LINK SCREENING" title="Five-link comparison" meta="Equal-budget results supporting selection of L6" />
          <DownloadItem href="reproducibility/l6_extension/results/independent_replay_audit.json" label="JSON · AUDIT" title="Independent extension audit" meta="Replay checks for the reported extended result" />
          <DownloadItem href="reproducibility/l6_extension/results/l6_mechanism_replay.npz" label="NPZ · PHASE DATA" title="L6 mechanism replay arrays" meta="All 76 phase states, endpoint paths, targets, link definitions, and the periodic L6 law" />
          <DownloadItem href="reproducibility/l6_extension/code/build_l6_videos.py" label="PYTHON · VIDEO SOURCE" title="Rebuild both L6 videos" meta="Nature-style curve animation and synchronized three-view mechanism rendering" />
        </div>
        <p className="archive-note"><b>Pairing semantics.</b> In the frozen contract, the historical <code>same_time</code> wording denotes retained wrist–tip index pairing on one normalized phase coordinate; it is not evidence of synchronized camera exposures. The archived contract, numerical target coordinates, and published source hashes remain unchanged.</p>
        <p className="archive-note"><b>Manuscript event.</b> The original 12.00-hour run evaluated 4,669,502 candidates and accepted 1,149,359 at all sampled phases. The verified event occurred at evaluation 1,074,004 and gives Tip 45.43 mm, Wrist 45.56 mm, and coupled 45.49 mm. Event replay differs by at most 6.82 × 10⁻¹³ and detects no bound violation. Because run-level finalization was incomplete, no original-run final-checkpoint hash is claimed.</p>
        <p className="archive-note"><b>Historical cold start.</b> Seed 20260888 reached a terminal formal score of 47.824 mm and reproduced the same approximate 45–48 mm regime without reproducing the same stochastic path. It is retained as provenance, not substituted for the manuscript event.</p>
        <p className="archive-note"><b>Evidence boundary.</b> This is a single-cycle, image-derived kinematic study based on uncalibrated and unsynchronized views. The 0.11-wing-length value is an imposed anatomical-regularization displacement, not measurement uncertainty. Optimization evidence comes from archived within-run histories without repeated-seed statistics, and feasibility is checked only at sampled phases. The present archive does not validate between-sample collision freedom, actuator force or synchronization, manufacturing tolerances, structural loads, aerodynamics, free flight, or cross-individual generalization.</p>
      </section>

      <footer><div className="brand"><span>FW</span><b>FALCON / SYNTHESIS</b></div><p>Paper, videos, optimization evidence, code, and source data · Khalifa University · 2026</p><a href="#top">BACK TO TOP ↑</a></footer>
    </main>
  );
}
