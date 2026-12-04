function makeReadmeMedia(opt)
% makeReadmeMedia  Abbildungen und Animationen fuer das README (Paper-Stil).
%
%   makeReadmeMedia()                            % alles nach Figures/readme
%   makeReadmeMedia(Only="teaser")               % nur eine Gruppe
%   makeReadmeMedia(Only="teaser", Preview=true) % nur Standbild (schnell)
%   makeReadmeMedia(Refresh=true)                % Episoden neu simulieren
%
%   Gruppen und Dateien (statische Abbildungen je in _light und _dark):
%     teaser    teaser.gif, teaser.mp4   PPO tuned (Median-Seed) auf der Kreisbahn,
%                                        mit Verlauf von EE-Fehler und Basis-Gierwinkel
%     coupling  coupling.gif, .mp4       Gelenkbahn fuer feste Basis, ausgefuehrt am
%                                        frei schwebenden Roboter (ideale Gelenkfolge,
%                                        Basis aus Impulserhaltung; nur Illustration,
%                                        kein Vergleichsregler des Papers)
%     setup     setup_*.png              Skizze der Aufgabe (Draufsicht, Koordinatensysteme)
%     pipeline  pipeline_*.png           Blockdiagramm Agent/Umgebung/Monitore
%     results   results_*.png            (a) erfolgreiche Laeufe mit 95-%-KI (Clopper-Pearson),
%                                        (b) K2 der erfolgreichen Laeufe
%     paths     paths_*.png              EE-Bahnen aller 10 Seeds je Konfiguration
%     stress    stress_*.png             erfolgreiche Laeufe je Stresstest
%
%   Grundlage: results/benchmark_v2 (Agenten, Analyse-CSVs). Je Agent wird die
%   Episode aus der nominalen Startpose neu simuliert (evaluateAgent) und mit
%   der Basispose im Cache abgelegt. Die Basisposition wird nicht geloggt; sie
%   folgt aus p_EE - R_base * FK(q) (stimmt mit dem Integral von v_base ueberein).
%   Fehlgeschlagene Laeufe brechen die meisten oder alle ihre 31 Evaluationsepisoden
%   ab, deshalb reicht die nominale Episode fuer die Bahnen-Abbildung.

    arguments
        opt.OutDir  (1,1) string = string(fullfile(projectRoot(), 'Figures', 'readme'))
        opt.Only    (1,:) string = ["teaser","coupling","setup","pipeline","results","paths","stress"]
        opt.OutRoot (1,1) string = string(fullfile(projectRoot(), 'results'))
        opt.Campaign (1,1) string = "benchmark_v2"
        opt.Refresh (1,1) logical = false
        opt.Preview (1,1) logical = false
    end

    if ~exist(opt.OutDir, 'dir'), mkdir(opt.OutDir); end
    if any(ismember(["teaser","coupling","setup","paths"], opt.Only))
        D = episodeData(opt);
    end

    if any(opt.Only == "teaser"),   makeTeaser(D, opt);   end
    if any(opt.Only == "coupling"), makeCoupling(D, opt); end
    for mode = ["light", "dark"]
        th = theme(mode);
        if any(opt.Only == "setup"),    saveFig(figSetup(D, th),    opt, "setup",    mode); end
        if any(opt.Only == "pipeline"), saveFig(figPipeline(th),    opt, "pipeline", mode); end
        if any(opt.Only == "results"),  saveFig(figResults(opt, th), opt, "results", mode); end
        if any(opt.Only == "paths"),    saveFig(figPaths(D, th),    opt, "paths",    mode); end
        if any(opt.Only == "stress"),   saveFig(figStress(opt, th), opt, "stress",   mode); end
    end
    fprintf('[makeReadmeMedia] fertig -> %s\n', opt.OutDir);
end

% =============================================================================
%  Daten
% =============================================================================

function D = episodeData(opt)
    cacheFile = fullfile(opt.OutRoot, opt.Campaign, 'readme_episodes.mat');
    if isfile(cacheFile) && ~opt.Refresh
        D = load(cacheFile);
        fprintf('[makeReadmeMedia] Episoden aus %s\n', cacheFile);
        D.naive = fixedBasePlan(D.cfg, loadRobot());
        return;
    end

    robot = loadRobot();
    R = analyzeBenchmark(opt.Campaign, OutRoot=opt.OutRoot);
    runs = R.runs;
    cfgs = configOrder();
    ep = struct([]);
    for c = cfgs
        for s = 0:9
            f = fullfile(opt.OutRoot, opt.Campaign, 'agents', sprintf('%s_s%d.mat', c, s));
            tmp = [tempname '.mat'];
            evaluateAgent(string(f), zeros(4, 1), LogFile=string(tmp));
            S = load(tmp, 'logs', 'cfg');
            delete(tmp);
            e = episodeFromLog(S.logs{1}, S.cfg, robot);
            e.config = c;
            e.seed = s;
            e.success = runs.success(runs.config == c & runs.seed == s);
            e.K2run = runs.K2(runs.config == c & runs.seed == s);
            ep = [ep; e]; %#ok<AGROW>
            fprintf('[makeReadmeMedia] %s s%d: terminated=%d (%s) t_end=%.1f s\n', ...
                c, s, e.terminated, e.reason, e.t(end));
        end
    end

    cfg = S.cfg;
    D = struct('ep', ep, 'cfg', cfg);
    save(cacheFile, '-struct', 'D');
    fprintf('[makeReadmeMedia] Cache -> %s\n', cacheFile);
    D.naive = fixedBasePlan(cfg, robot);
end

function e = episodeFromLog(lo, cfg, robot)
    [t, q]   = sig(lo, 'q');
    [~, pEE] = sig(lo, 'p_EE');
    quat = lo.getElement('basis_ori').Values.Data;
    [~, coll] = sig(lo, 'isCollision');
    [~, tau] = sig(lo, 'tau');
    pB = zeros(numel(t), 3);
    for k = 1:numel(t)
        T = getTransform(robot, q(k, :)', 'ee_link');
        pB(k, :) = pEE(k, :) - (quat2rotm(quat(k, :)) * T(1:3, 4))';
    end
    qlim = deg2rad([cfg.q1_lim_deg; repmat(cfg.qi_lim_deg, 3, 1)]);
    e.t = t; e.q = q; e.quat = quat; e.pEE = pEE; e.pB = pB; e.tau = tau;
    e.terminated = t(end) < cfg.T - 1e-6;
    if ~e.terminated
        e.reason = "";
    elseif any(coll > 0.5)
        e.reason = "contact";
    elseif any(min(q)' < qlim(:, 1) | max(q)' > qlim(:, 2))
        e.reason = "joint limit";
    else
        e.reason = "other";
    end
    [EE_ref] = referenceTrajectory(cfg, t');
    ref = EE_ref.Data;
    e.err = vecnorm(pEE(:, 1:2) - ref(:, 1:2), 2, 2);
end

function n = fixedBasePlan(cfg, robot)
% Gelenkbahn, die bei FESTER Basis den Endeffektor exakt auf der Sollbahn
% fuehrt, ausgefuehrt am FREI SCHWEBENDEN Roboter. Angenommen wird ideale
% Gelenkfolge (kein Regler, keine Momentengrenze); die Basisbewegung folgt
% aus der Impulserhaltung (Gesamtimpuls null, ebene Bewegung). Der gesamte
% Endeffektor-Fehler kommt damit aus der Kopplung Arm <-> Basis.
% Geprueft gegen das Simscape-Log einer PPO-Episode: gleiche Basisbahn
% (< 0.01 mm, < 0.001 deg).
    [Q, dQ, t] = naiveJointReference(cfg, robot);
    fr = floatingRobot(cfg);
    N = numel(t);
    xb = zeros(N, 3);                                   % [x y Gierwinkel] der Basis
    rate = @(xb, q, dq) -momentumSplit(fr, [xb(:); q], dq);
    for k = 1:N - 1
        h  = t(k+1) - t(k);
        d1 = rate(xb(k, :), Q(:, k), dQ(:, k));
        d2 = rate(xb(k, :)' + h * d1, Q(:, k+1), dQ(:, k+1));
        xb(k+1, :) = xb(k, :) + 0.5 * h * (d1 + d2)';
    end
    n.t = t'; n.q = Q'; n.Qref = Q'; n.tref = t';
    n.pB = [xb(:, 1:2), zeros(N, 1)];
    n.quat = [cos(xb(:, 3) / 2), zeros(N, 2), sin(xb(:, 3) / 2)];
    n.pEE = zeros(N, 3);
    for k = 1:N
        T = getTransform(robot, Q(:, k), 'ee_link');
        n.pEE(k, :) = n.pB(k, :) + (quat2rotm(n.quat(k, :)) * T(1:3, 4))';
    end
    ref = referenceTrajectory(cfg, t).Data;
    n.err = vecnorm(n.pEE(:, 1:2) - ref(:, 1:2), 2, 2);
    n.terminated = false; n.reason = "";
    fprintf(['[makeReadmeMedia] Fixed-Base-Plan am frei schwebenden Roboter: EE-Fehler max %.1f cm, ' ...
             'Ende %.1f cm, Basis-Drift max %.1f cm, Gierwinkel max %.1f deg\n'], 100*max(n.err), ...
        100*n.err(end), 100*max(vecnorm(n.pB, 2, 2)), rad2deg(max(abs(xb(:, 3)))));
end

function d = momentumSplit(fr, x, dq)
% Impuls der virtuellen Basis-Koordinaten: M_bb * dx_b + M_bm * dq = 0
    M = massMatrix(fr, x);
    d = M(1:3, 1:3) \ (M(1:3, 4:7) * dq);
end

function fr = floatingRobot(cfg)
% Arm aus der URDF auf einer ebenen frei schwebenden Basis (x, y, Gierwinkel).
% Massen wie benchmarkConfig (Gesamtwerte je Koerper).
    arm = importrobot(fullfile(projectRoot(), 'SpaceRobot.urdf'), 'DataFormat', 'column');
    for i = 1:4
        b = arm.getBody(sprintf('link%d', i));
        if abs(b.Mass - cfg.robot.m_link) > 1e-9
            error('makeReadmeMedia:mass', 'URDF-Masse von link%d weicht von benchmarkConfig ab.', i);
        end
    end
    fr = rigidBodyTree('DataFormat', 'column', 'MaxNumBodies', 12);
    fr.Gravity = [0 0 0];
    names = ["vx", "vy", "base_link"]; types = ["prismatic", "prismatic", "revolute"];
    axes_ = [1 0 0; 0 1 0; 0 0 1]; parents = ["base", "vx", "vy"];
    for i = 1:3
        b = rigidBody(char(names(i)));
        j = rigidBodyJoint(char("j_" + names(i)), char(types(i)));
        j.JointAxis = axes_(i, :);
        b.Joint = j;
        if i < 3
            b.Mass = 0; b.Inertia = zeros(1, 6);
        else
            b.Mass = cfg.robot.m_base; b.Inertia = [cfg.robot.I_base 0 0 0];
        end
        addBody(fr, b, char(parents(i)));
    end
    addSubtree(fr, 'base_link', subtree(arm, 'link1'));
end

function [Q, dQ, t] = naiveJointReference(cfg, robot)
% Gelenkbahn, die den Endeffektor bei FESTER Basis exakt auf der Sollbahn
% fuehrt (Resolved Rate mit gedaempfter Pseudoinversen, Start in q = 0).
    t = 0:cfg.Ts:cfg.T;
    P = referenceTrajectory(cfg, t).Data;
    N = numel(t);
    Q = zeros(4, N);
    q = zeros(4, 1);
    for k = 1:N
        Q(:, k) = q;
        if k == N, break; end
        J  = geometricJacobian(robot, q, 'ee_link');
        Jp = J(4:5, :);
        T  = getTransform(robot, q, 'ee_link');
        v  = (P(k+1, 1:2) - P(k, 1:2))' / cfg.Ts + 5 * (P(k, 1:2)' - T(1:2, 4));
        q  = q + Jp' * ((Jp * Jp' + 1e-4 * eye(2)) \ v) * cfg.Ts;
    end
    dQ = gradient(Q, cfg.Ts);
end

% =============================================================================
%  Animationen: Teaser (PPO tuned) und Kopplung (Fixed-Base-Plan)
% =============================================================================

function makeTeaser(D, opt)
    th = theme("light");
    e = pickMedian(D.ep, "PPO_optimized");
    fprintf('[makeReadmeMedia] Teaser: PPO_optimized Seed %d\n', e.seed);
    A = animFigure(th, D.cfg, e.t);
    ghostBase(A.ax, th);
    rb = drawRobot(A.ax, th, 1, th.blue);
    tr = plot3(A.ax, nan, nan, nan, '-', 'Color', th.blue, 'LineWidth', 2.2);
    legendRow(A.ov, th, 0.02, 0.045, {'reference', 'end-effector path', 'base at $t = 0$'}, ...
        {th.ref, th.blue, th.muted}, {'--', '-', ':'});
    yaw = rad2deg(yawOf(e.quat));
    [hE, mE] = growLine(A.e1, th.blue, [0, 1.15 * max(100 * e.err)]);
    [hY, mY] = growLine(A.e2, th.blue, 1.3 * max(abs(yaw)) * [-1 1]);

    frames = renderEpisode(A.fig, e, opt.Preview, @(k) step(k));
    finish(frames, fullfile(opt.OutDir, 'teaser'), opt.Preview, 2.0);
    close(A.fig);

    function step(k)
        updateRobot(rb, e.q(k, :)', e.quat(k, :), e.pB(k, :));
        set(tr, 'XData', e.pEE(1:k, 1), 'YData', e.pEE(1:k, 2), 'ZData', e.pEE(1:k, 3) + 0.002);
        setGrow(hE, mE, e.t, 100 * e.err, k);
        setGrow(hY, mY, e.t, yaw, k);
        A.time.String = sprintf('$t = %.1f$ s', e.t(k));
    end
end

function makeCoupling(D, opt)
    th = theme("light");
    n = D.naive;
    A = animFigure(th, D.cfg, n.t);
    gh = drawRobot(A.ax, th, 0.22, th.muted);       % Plan mit fester Basis
    rb = drawRobot(A.ax, th, 1, th.orange);         % frei schwebend
    tr = plot3(A.ax, nan, nan, nan, '-', 'Color', th.orange, 'LineWidth', 2.2);
    legendRow(A.ov, th, 0.02, 0.045, {'reference', 'end-effector path, free-floating', ...
        'same joint motion, fixed base'}, {th.ref, th.orange, th.muted}, {'--', '-', '-'});
    yaw = rad2deg(yawOf(n.quat));
    [hE, mE] = growLine(A.e1, th.orange, [0, 1.1 * max(100 * n.err)]);
    [hY, mY] = growLine(A.e2, th.orange, [min(0, 1.1 * min(yaw)), 1.1 * max(abs(yaw))]);

    frames = renderEpisode(A.fig, n, opt.Preview, @(k) step(k));
    finish(frames, fullfile(opt.OutDir, 'coupling'), opt.Preview, 2.5);
    close(A.fig);

    function step(k)
        updateRobot(gh, interp1(n.tref, n.Qref, n.t(k))', [1 0 0 0], [0 0 0]);
        updateRobot(rb, n.q(k, :)', n.quat(k, :), n.pB(k, :));
        set(tr, 'XData', n.pEE(1:k, 1), 'YData', n.pEE(1:k, 2), 'ZData', n.pEE(1:k, 3) + 0.002);
        setGrow(hE, mE, n.t, 100 * n.err, k);
        setGrow(hY, mY, n.t, yaw, k);
        A.time.String = sprintf('$t = %.1f$ s', n.t(k));
    end
end

function A = animFigure(th, cfg, t)
% (a) 3D-Ansicht links, (b) EE-Fehler und (c) Basis-Gierwinkel rechts.
    A.fig = figure('Visible', 'off', 'Color', th.bg, 'Units', 'pixels', 'Position', [50 50 1280 450]);
    ax = axes(A.fig, 'Position', [0.0 0.10 0.64 0.84], 'Color', 'none', 'Clipping', 'off');
    hold(ax, 'on'); axis(ax, 'equal'); axis(ax, 'off');
    xlim(ax, [-0.65 4.75]); ylim(ax, [-0.65 0.8]); zlim(ax, [-0.55 0.55]);
    view(ax, -6, 64); camproj(ax, 'perspective'); camzoom(ax, 1.75);
    light(ax, 'Position', [1 -2 4], 'Style', 'infinite');
    light(ax, 'Position', [-3 3 2], 'Style', 'infinite', 'Color', 0.3 * [1 1 1]);
    ref = referenceTrajectory(cfg, t').Data;
    plot3(ax, ref(:, 1), ref(:, 2), ref(:, 3), '--', 'Color', th.ref, 'LineWidth', 1.4);
    A.ax = ax;

    A.e1 = axes(A.fig, 'Position', [0.71 0.58 0.27 0.33]);
    A.e2 = axes(A.fig, 'Position', [0.71 0.13 0.27 0.33]);
    for a = [A.e1, A.e2]
        styleAxes(a, th); hold(a, 'on'); xlim(a, [0 cfg.T]);
    end
    ylabel(A.e1, 'EE error $\|\mathbf{e}_p\|$ (cm)', 'Interpreter', 'latex', 'FontSize', 12, 'Color', th.ink);
    ylabel(A.e2, 'Base yaw $\psi$ (deg)', 'Interpreter', 'latex', 'FontSize', 12, 'Color', th.ink);
    xlabel(A.e2, 'Time (s)', 'FontSize', 10, 'Color', th.ink);
    set(A.e1, 'XTickLabel', []); xlabel(A.e1, '');

    A.ov = axes(A.fig, 'Position', [0 0 1 1], 'Color', 'none', 'XLim', [0 1], 'YLim', [0 1], 'HitTest', 'off');
    axis(A.ov, 'off'); hold(A.ov, 'on');
    tx(A.ov, 0.015, 0.95, '(a)', th, 'FontWeight', 'bold');
    A.time = text(A.ov, 0.05, 0.95, '', 'Interpreter', 'latex', 'FontSize', 13, 'Color', th.ink);
    tx(A.ov, 0.655, 0.95, '(b)', th, 'FontWeight', 'bold');
    tx(A.ov, 0.655, 0.50, '(c)', th, 'FontWeight', 'bold');
end

function [h, m] = growLine(ax, col, yl)
    h = plot(ax, nan, nan, '-', 'Color', col, 'LineWidth', 1.6);
    m = plot(ax, nan, nan, 'o', 'MarkerSize', 5, 'MarkerFaceColor', col, 'MarkerEdgeColor', 'none');
    if yl(1) < 0, yline(ax, 0, '-', 'Color', [0.6 0.6 0.6], 'LineWidth', 0.6); end
    ylim(ax, yl + [0 1e-9]);
end

function setGrow(h, m, t, y, k)
    set(h, 'XData', t(1:k), 'YData', y(1:k));
    set(m, 'XData', t(k), 'YData', y(k));
end

% =============================================================================
%  Abbildung: Aufgabe (Draufsicht)
% =============================================================================

function fig = figSetup(D, th)
% Skizze mit Koordinatensystemen. Basisverschiebung und -drehung sind zur
% Lesbarkeit vergroessert (Hinweis in der Bildunterschrift des README).
    robot = loadRobot();
    e = pickMedian(D.ep, "PPO_optimized");
    k = find(e.t >= 3.6, 1);
    q = e.q(k, :)';
    psi = deg2rad(4); pB = [0.20 0.15];
    Rb = [cos(psi) -sin(psi); sin(psi) cos(psi)];

    fig = figure('Visible', 'off', 'Color', th.bg, 'Units', 'pixels', 'Position', [50 50 1200 470]);
    ax = axes(fig, 'Position', [0.02 0.02 0.96 0.96], 'Color', 'none');
    hold(ax, 'on'); axis(ax, 'equal'); axis(ax, 'off');
    xlim(ax, [-0.9 4.9]); ylim(ax, [-0.95 1.05]);

    % Referenz
    t = linspace(0, D.cfg.T, 200);
    ref = referenceTrajectory(D.cfg, t).Data;
    c = [4.0 0];
    plot(ax, ref(:, 1), ref(:, 2), '--', 'Color', th.ref, 'LineWidth', 1.3);
    plot(ax, c(1), c(2), '+', 'Color', th.ink2, 'MarkerSize', 8);
    arrowLine(ax, [c; c + 0.5 * [cosd(140) sind(140)]], th.ink2, 0.06);
    tex(ax, c(1) - 0.13, c(2) + 0.05, '$r$', th, 'HorizontalAlignment', 'right');
    tex(ax, c(1) + 0.04, c(2) - 0.07, '$\mathbf{c}$', th);
    plot(ax, 4.5, 0, 'o', 'MarkerSize', 6, 'MarkerFaceColor', th.bg, 'MarkerEdgeColor', th.ref, 'LineWidth', 1.2);
    tex(ax, 4.56, -0.09, '$\mathbf{p}_\mathrm{ref}(0)$', th);
    tex(ax, 4.47, 0.47, '$\mathbf{p}_\mathrm{ref}(t)$', th);
    arrowLine(ax, ref(70:76, 1:2), th.ref, 0.07);

    % Basis: Ausgangslage (gestrichelt) und aktuelle Lage
    sq = [-0.5 -0.5; 0.5 -0.5; 0.5 0.5; -0.5 0.5; -0.5 -0.5];
    plot(ax, sq(:, 1), sq(:, 2), ':', 'Color', th.muted, 'LineWidth', 1.1);
    sb = (Rb * sq')' + pB;
    patch(ax, sb(:, 1), sb(:, 2), th.base, 'EdgeColor', th.baseEdge, 'LineWidth', 1.2, 'FaceAlpha', 0.9);
    tex(ax, pB(1) - 0.05, pB(2) - 0.28, '$m_b,\ \mathbf{I}_b$', th, 'HorizontalAlignment', 'center', ...
        'Color', hex('#1a1a1a'));

    % Arm
    P = zeros(5, 2);
    names = ["link1", "link2", "link3", "link4", "ee_link"];
    for i = 1:5
        T = getTransform(robot, q, char(names(i)));
        P(i, :) = (Rb * T(1:2, 4))' + pB;
    end
    plot(ax, P(:, 1), P(:, 2), '-', 'Color', th.link * 0.85, 'LineWidth', 7);
    plot(ax, P(1:4, 1), P(1:4, 2), 'o', 'MarkerSize', 9, 'MarkerFaceColor', th.joint, 'MarkerEdgeColor', th.bg, 'LineWidth', 1);
    plot(ax, P(5, 1), P(5, 2), 'o', 'MarkerSize', 8, 'MarkerFaceColor', th.blue, 'MarkerEdgeColor', th.bg, 'LineWidth', 1);

    % Gelenkwinkel q_i: Winkel zur Verlaengerung des vorherigen Glieds
    ang = psi + cumsum(q)';
    prev = [psi, ang(1:3)];
    for i = 1:4
        J = P(i, :);
        plot(ax, J(1) + [0 0.42] * cos(prev(i)), J(2) + [0 0.42] * sin(prev(i)), ':', 'Color', th.muted, 'LineWidth', 1);
        a = linspace(prev(i), ang(i), 30);
        r = 0.26;
        plot(ax, J(1) + r * cos(a), J(2) + r * sin(a), '-', 'Color', th.ink2, 'LineWidth', 1);
        am = mean(a([1 end]));
        rl = 0.40;
        if abs(q(i)) < deg2rad(25)          % kleiner Winkel: Label neben den Bogen
            am = prev(i) + sign(q(i) + eps) * deg2rad(35); rl = 0.30;
        end
        tex(ax, J(1) + rl * cos(am), J(2) + rl * sin(am), sprintf('$q_%d$', i), th, ...
            'HorizontalAlignment', 'center');
    end
    % Glied 2: Laenge und Masse
    mid = P(2, :) + 0.62 * (P(3, :) - P(2, :)); d = P(3, :) - P(2, :); nrm = [-d(2) d(1)] / norm(d);
    tex(ax, mid(1) - 0.15 * nrm(1), mid(2) - 0.15 * nrm(2), '$l = 1$ m, $m_l$', th, ...
        'HorizontalAlignment', 'center', 'Rotation', atan2d(d(2), d(1)));

    % EE und Fehlervektor
    pr = referenceTrajectory(D.cfg, e.t(k) + [0 0.01]).Data;
    pr = pr(1, :);
    arrowLine(ax, [P(5, :); pr(1:2)], th.crit, 0.06);
    plot(ax, pr(1), pr(2), 'o', 'MarkerSize', 5, 'MarkerFaceColor', th.ref, 'MarkerEdgeColor', 'none');
    tex(ax, P(5, 1) - 0.08, P(5, 2) + 0.10, '$\mathbf{p}_e$', th, 'HorizontalAlignment', 'right');
    em = mean([P(5, :); pr(1:2)]);
    tex(ax, em(1) + 0.06, em(2) + 0.04, '$\mathbf{e}_p$', th, 'Color', th.crit);

    % Koordinatensysteme
    frame(ax, [0 0], 0, 0.30, th.muted, '\{W\}', th, [-0.04 -0.10]);
    frame(ax, pB, psi, 0.30, th.ink, '\{B\}', th, [-0.04 0.09]);
    a = linspace(0, psi, 10);
    plot(ax, pB(1) + 0.24 * cos(a), pB(2) + 0.24 * sin(a), '-', 'Color', th.ink2, 'LineWidth', 1);
    plot(ax, pB(1) + [0 0.30], pB(2) + [0 0], ':', 'Color', th.muted, 'LineWidth', 1);
    tex(ax, pB(1) + 0.22, pB(2) - 0.07, '$\psi$', th, 'FontSize', 13);
end

function frame(ax, o, a, L, col, name, th, loff)
    R = [cos(a) -sin(a); sin(a) cos(a)];
    arrowLine(ax, [o; o + (R * [L; 0])'], col, 0.06);
    arrowLine(ax, [o; o + (R * [0; L])'], col, 0.06);
    tex(ax, o(1) + (R(1, :) * [L + 0.06; 0]), o(2) + (R(2, :) * [L + 0.06; 0]), '$x$', th, 'Color', col);
    tex(ax, o(1) + (R(1, :) * [0; L + 0.08]), o(2) + (R(2, :) * [0; L + 0.08]), '$y$', th, 'Color', col);
    tex(ax, o(1) + loff(1), o(2) + loff(2), ['$' name '$'], th, 'Color', col, 'HorizontalAlignment', 'right');
end

% =============================================================================
%  Abbildung: Blockdiagramm
% =============================================================================

function fig = figPipeline(th)
    fig = figure('Visible', 'off', 'Color', th.bg, 'Units', 'pixels', 'Position', [50 50 1150 470]);
    ax = axes(fig, 'Position', [0.01 0.01 0.98 0.98], 'Color', 'none');
    hold(ax, 'on'); axis(ax, 'off');
    xlim(ax, [0 100]); ylim(ax, [-1 42]);

    % Umgebung (Rahmen)
    rectangle(ax, 'Position', [1 0 98 29], 'Curvature', 0.04, 'EdgeColor', th.muted, ...
        'LineStyle', '--', 'LineWidth', 1);
    tx(ax, 2.5, 27.4, 'Environment  (Simulink, Simscape Multibody)', th, 'FontSize', 10, 'Color', th.ink2);

    % Agent
    box(ax, [24 32 52 9], th);
    tex(ax, 50, 37.6, 'Agent: policy $\pi_\theta(\mathbf{a}_t \mid \mathbf{o}_t)$', th, 'HorizontalAlignment', 'center', 'FontSize', 14);
    tx(ax, 50, 34.2, 'PPO, TRPO, PG, DDPG, TD3, SAC  (MATLAB RL Toolbox),  agent step 0.1 s', th, ...
        'HorizontalAlignment', 'center', 'FontSize', 10, 'Color', th.ink2);

    % Saettigung, Roboter, Referenz
    box(ax, [77 12 19 9], th);
    tx(ax, 86.5, 18.2, 'Saturation', th, 'HorizontalAlignment', 'center', 'FontSize', 11);
    tex(ax, 86.5, 14.6, '$|\tau_i| \le \tau_{\max} = 2$ N m', th, 'HorizontalAlignment', 'center', 'FontSize', 12);

    box(ax, [44 9 26 16], th);
    tx(ax, 57, 21.6, 'Free-floating space robot', th, 'HorizontalAlignment', 'center', 'FontSize', 11.5, 'FontWeight', 'bold');
    tx(ax, 57, 18.2, 'base: unactuated 6-DOF joint', th, 'HorizontalAlignment', 'center', 'FontSize', 10, 'Color', th.ink2);
    tx(ax, 57, 15.4, 'arm: 4 revolute joints', th, 'HorizontalAlignment', 'center', 'FontSize', 10, 'Color', th.ink2);
    tex(ax, 57, 12.2, 'zero gravity, ode4, $h = 0.01$ s', th, 'HorizontalAlignment', 'center', 'FontSize', 11, 'Color', th.ink2);

    box(ax, [44 1.5 26 5.5], th);
    tex(ax, 57, 4.25, 'Reference $\mathbf{p}_\mathrm{ref}(t),\ \dot{\mathbf{p}}_\mathrm{ref}(t)$', th, 'HorizontalAlignment', 'center', 'FontSize', 12);

    % Ausgaenge links
    box(ax, [5 18.5 27 7], th);
    tex(ax, 18.5, 22, 'Observation $\mathbf{o}_t$ (23-dim.)', th, 'HorizontalAlignment', 'center', 'FontSize', 12);
    box(ax, [5 10 27 7], th);
    tex(ax, 18.5, 13.5, 'Reward $r_t$', th, 'HorizontalAlignment', 'center', 'FontSize', 12);
    box(ax, [5 1.5 27 7], th);
    tx(ax, 18.5, 6.0, 'Safety monitors', th, 'HorizontalAlignment', 'center', 'FontSize', 11);
    tx(ax, 18.5, 3.4, 'contact · joint limits · momentum', th, 'HorizontalAlignment', 'center', 'FontSize', 9.5, 'Color', th.ink2);

    % Pfeile
    arrowLine(ax, [76 36.5; 86.5 36.5; 86.5 21], th.ink, 1.1);
    tex(ax, 77.5, 38.6, '$\mathbf{a}_t = \tau_t \in \mathbf{R}^4$', th, 'FontSize', 12);
    arrowLine(ax, [77 16.5; 70 16.5], th.ink, 1.1);
    arrowLine(ax, [44 16.5; 38 16.5], th.ink, 0);
    plot(ax, [38 38], [4.25 22], '-', 'Color', th.ink, 'LineWidth', 1.2);
    arrowLine(ax, [38 22; 32 22], th.ink, 1.1);
    arrowLine(ax, [38 13.5; 32 13.5], th.ink, 1.1);
    arrowLine(ax, [38 5; 32 5], th.ink, 1.1);
    arrowLine(ax, [44 4.25; 38 4.25], th.ink, 0);
    tx(ax, 39, 17.6, 'state', th, 'FontSize', 9, 'Color', th.ink2);
    % zurueck zum Agenten
    plot(ax, [5 3], [22 22], '-', 'Color', th.ink, 'LineWidth', 1.2);
    plot(ax, [5 3], [13.5 13.5], '-', 'Color', th.ink, 'LineWidth', 1.2);
    plot(ax, [5 3], [5 5], '-', 'Color', th.ink, 'LineWidth', 1.2);
    arrowLine(ax, [3 5; 3 36.5; 24 36.5], th.ink, 1.1);
    tex(ax, 4.5, 38.6, '$\mathbf{o}_t,\ r_t,\ \mathrm{isDone}_t$', th, 'FontSize', 12);
end

function box(ax, pos, th)
    rectangle(ax, 'Position', pos, 'Curvature', 0.12, 'FaceColor', th.box, 'EdgeColor', th.boxEdge, 'LineWidth', 1);
end

% =============================================================================
%  Abbildung: Ergebnisse (Zuverlaessigkeit und Genauigkeit)
% =============================================================================

function fig = figResults(opt, th)
    runs = readtable(fullfile(opt.OutRoot, opt.Campaign, 'analysis', 'nominal_runs.csv'), 'TextType', 'string');
    cfgs = configOrder();
    n = numel(cfgs);
    fig = figure('Visible', 'off', 'Color', th.bg, 'Units', 'pixels', 'Position', [50 50 1200 430]);

    % (a) Anteil erfolgreicher Laeufe mit 95-%-KI (Clopper-Pearson)
    a1 = axes(fig, 'Position', [0.12 0.15 0.36 0.74]);
    styleAxes(a1, th); hold(a1, 'on');
    for i = 1:n
        r = runs(runs.config == cfgs(i), :);
        x = sum(r.success); N = height(r);
        [p, ci] = binofit(x, N, 0.05);
        plot(a1, 100 * ci, [i i], '-', 'Color', th.blue, 'LineWidth', 1.6);
        plot(a1, 100 * ci, [i i], '|', 'Color', th.blue, 'MarkerSize', 8, 'LineWidth', 1.6);
        plot(a1, 100 * p, i, 'o', 'MarkerSize', 7, 'MarkerFaceColor', th.blue, 'MarkerEdgeColor', th.bg);
        tx(a1, 103, i, sprintf('%d/%d', x, N), th, 'FontSize', 10, 'Color', th.ink2, 'Clipping', 'off');
    end
    set(a1, 'YDir', 'reverse', 'YTick', 1:n, 'YTickLabel', configLabel(cfgs), 'YGrid', 'off');
    ylabel(a1, '');
    xlim(a1, [0 100]); ylim(a1, [0.4 n + 0.6]);
    xlabel(a1, 'Successful runs (%), 95 % CI', 'Color', th.ink);
    set(a1, 'TickLength', [0 0]);
    title(a1, '(a)  Reliability', 'Color', th.ink, 'FontSize', 11, 'FontWeight', 'bold', ...
        'HorizontalAlignment', 'left', 'Units', 'normalized', 'Position', [-0.29 1.03]);

    % (b) K2 der erfolgreichen Laeufe
    a2 = axes(fig, 'Position', [0.60 0.15 0.37 0.74]);
    styleAxes(a2, th); hold(a2, 'on');
    for i = 1:n
        r = runs(runs.config == cfgs(i) & runs.success == 1, :);
        if isempty(r), continue; end
        jit = 0.22 * (((1:height(r))' - 0.5) / height(r) - 0.5);
        scatter(a2, r.K2, i + jit, 26, th.blue, 'filled', 'MarkerFaceAlpha', 0.75, ...
            'MarkerEdgeColor', th.bg, 'LineWidth', 0.5);
        m = median(r.K2);
        plot(a2, [m m], i + [-0.3 0.3], '-', 'Color', th.ink, 'LineWidth', 2);
    end
    set(a2, 'XScale', 'log', 'YDir', 'reverse', 'YTick', 1:n, 'YTickLabel', [], 'YGrid', 'off', ...
        'TickLength', [0 0], 'XMinorGrid', 'off');
    ylabel(a2, '');
    xlim(a2, [1e-3 1]); ylim(a2, [0.4 n + 0.6]);
    xlabel(a2, 'K2: mean squared EE error (m$^2$)', 'Interpreter', 'latex', 'Color', th.ink, 'FontSize', 12);
    title(a2, '(b)  Tracking accuracy of successful runs', 'Color', th.ink, 'FontSize', 11, ...
        'FontWeight', 'bold', 'HorizontalAlignment', 'left', 'Units', 'normalized', 'Position', [0 1.03]);
    tx(a2, 1.05e-3, n + 0.45, 'bar: median', th, 'FontSize', 9, 'Color', th.muted);
end

% =============================================================================
%  Abbildung: EE-Bahnen aller Seeds
% =============================================================================

function fig = figPaths(D, th)
    cfgs = configOrder();
    fig = figure('Visible', 'off', 'Color', th.bg, 'Units', 'pixels', 'Position', [50 50 1400 560]);
    ref = referenceTrajectory(D.cfg, 0:D.cfg.Ts:D.cfg.T).Data;
    tl = tiledlayout(fig, 2, 4, 'TileSpacing', 'compact', 'Padding', 'compact');
    letters = 'abcdefg';
    for i = 1:numel(cfgs)
        ax = nexttile(tl);
        styleAxes(ax, th); hold(ax, 'on');
        plot(ax, ref(:, 1), ref(:, 2), '--', 'Color', th.ref, 'LineWidth', 1.2);
        E = D.ep([D.ep.config] == cfgs(i));
        [~, ord] = sort([E.success]);
        E = E(ord);
        for j = 1:numel(E)
            if E(j).success
                plot(ax, E(j).pEE(:, 1), E(j).pEE(:, 2), '-', 'Color', th.blue, 'LineWidth', 1.2);
            else
                plot(ax, E(j).pEE(:, 1), E(j).pEE(:, 2), '-', 'Color', th.fail, 'LineWidth', 0.9);
            end
            if E(j).terminated
                plot(ax, E(j).pEE(end, 1), E(j).pEE(end, 2), 'x', 'Color', th.crit, 'MarkerSize', 8, 'LineWidth', 1.6);
            end
        end
        axis(ax, 'equal'); xlim(ax, [1.15 4.65]); ylim(ax, [-0.95 1.0]);
        title(ax, sprintf('(%s)  %s', letters(i), configLabel(cfgs(i))), 'Color', th.ink, 'FontSize', 11, ...
            'FontWeight', 'bold');
        subtitle(ax, sprintf('%d/10 runs successful', sum([E.success])), 'Color', th.ink2, 'FontSize', 9.5);
        if i <= 3, xlabel(ax, ''); set(ax, 'XTickLabel', []); end
        if ~ismember(i, [1 5]), ylabel(ax, ''); set(ax, 'YTickLabel', []); end
    end
    ax = nexttile(tl);
    axis(ax, 'off'); set(ax, 'Color', 'none'); hold(ax, 'on'); xlim(ax, [0 1]); ylim(ax, [0 1]);
    y = [0.80 0.64 0.48 0.32];
    plot(ax, [0.04 0.18], y([1 1]), '--', 'Color', th.ref, 'LineWidth', 1.2);
    plot(ax, [0.04 0.18], y([2 2]), '-', 'Color', th.blue, 'LineWidth', 1.4);
    plot(ax, [0.04 0.18], y([3 3]), '-', 'Color', th.fail, 'LineWidth', 1.1);
    plot(ax, 0.11, y(4), 'x', 'Color', th.crit, 'MarkerSize', 9, 'LineWidth', 1.8);
    lbl = {'reference', 'successful run', 'failed run', 'episode terminated'};
    for k = 1:4
        tx(ax, 0.24, y(k), lbl{k}, th, 'FontSize', 10);
    end
    tx(ax, 0.04, 0.10, {'Nominal start pose,', 'one line per seed'}, th, 'FontSize', 9.5, ...
        'Color', th.ink2, 'VerticalAlignment', 'bottom');
end

% =============================================================================
%  Abbildung: Stresstests
% =============================================================================

function fig = figStress(opt, th)
    conds = ["nominal","noise","tau_sat_075","tau_sat_03","disturbance","param_15","combined"];
    clab  = {{'Nominal'}, {'Sensor', 'noise'}, {'Torque limit', '×0.75'}, {'Torque limit', '×0.3'}, ...
             {'Disturbance', 'torque'}, {'Inertial param.', '×1.5'}, {'All', 'combined'}};
    cfgs = configOrder();
    V = nan(numel(cfgs), numel(conds));
    for j = 1:numel(conds)
        T = readtable(fullfile(opt.OutRoot, opt.Campaign, 'analysis', conds(j) + "_table1_robustness.csv"), ...
            'TextType', 'string');
        for i = 1:numel(cfgs)
            r = T(T.config == cfgs(i), :);
            if ~isempty(r), V(i, j) = r.nSuccess; end
        end
    end
    fig = figure('Visible', 'off', 'Color', th.bg, 'Units', 'pixels', 'Position', [50 50 1000 430]);
    ax = axes(fig, 'Position', [0.13 0.03 0.85 0.80]);
    hold(ax, 'on');
    for i = 1:numel(cfgs)
        for j = 1:numel(conds)
            c = th.ramp(1, :) + (th.ramp(2, :) - th.ramp(1, :)) * V(i, j) / 10;
            rectangle(ax, 'Position', [j - 0.5, i - 0.5, 1, 1], 'FaceColor', c, 'EdgeColor', th.bg, 'LineWidth', 2);
            L = 0.2126 * c(1) + 0.7152 * c(2) + 0.0722 * c(3);
            tc = [1 1 1]; if L > 0.45, tc = hex('#1a1a1a'); end
            text(ax, j, i, sprintf('%d', V(i, j)), 'HorizontalAlignment', 'center', 'Color', tc, ...
                'FontSize', 11, 'FontName', th.font);
        end
    end
    for j = 1:numel(conds)
        text(ax, j, 0.38, clab{j}, 'HorizontalAlignment', 'center', 'VerticalAlignment', 'bottom', ...
            'Color', th.ink, 'FontSize', 10, 'FontName', th.font, 'Interpreter', 'none');
    end
    for i = 1:numel(cfgs)
        tx(ax, 0.42, i, configLabel(cfgs(i)), th, 'HorizontalAlignment', 'right', 'FontSize', 11);
    end
    set(ax, 'YDir', 'reverse', 'Color', 'none'); axis(ax, 'off');
    xlim(ax, [0.5 numel(conds) + 0.5]); ylim(ax, [-0.55 numel(cfgs) + 0.5]);
end

% =============================================================================
%  3D-Roboter
% =============================================================================

function R = drawRobot(ax, th, alpha, eeCol)
% Geometrie wie SpaceRobot.urdf: Basis-Wuerfel 1 m, vier Glieder 1 m mit r = 5 cm.
    R.hb = hgtransform(ax);
    [V, F] = cubeMesh(0.5);
    patch('Parent', R.hb, 'Vertices', V, 'Faces', F, 'FaceColor', th.base, 'EdgeColor', th.baseEdge, ...
        'FaceAlpha', alpha, 'EdgeAlpha', alpha, 'LineWidth', 0.8, 'FaceLighting', 'gouraud', ...
        'AmbientStrength', 0.5, 'DiffuseStrength', 0.6, 'SpecularStrength', 0.3);
    [cx, cy, cz] = cylinder(0.05, 28);
    [sx, sy, sz] = sphere(24);
    for i = 1:4
        R.hl(i) = hgtransform(ax);
        surf(cz, cx, cy, 'Parent', R.hl(i), 'FaceColor', th.link, 'EdgeColor', 'none', 'FaceAlpha', alpha, ...
            'FaceLighting', 'gouraud', 'AmbientStrength', 0.45, 'SpecularStrength', 0.4);
        surf(0.08*sx, 0.08*sy, 0.08*sz, 'Parent', R.hl(i), 'FaceColor', th.joint, 'EdgeColor', 'none', ...
            'FaceAlpha', alpha, 'FaceLighting', 'gouraud', 'AmbientStrength', 0.5);
    end
    R.he = hgtransform(ax);
    surf(0.065*sx, 0.065*sy, 0.065*sz, 'Parent', R.he, 'FaceColor', eeCol, 'EdgeColor', 'none', ...
        'FaceAlpha', alpha, 'FaceLighting', 'gouraud', 'AmbientStrength', 0.7);
    R.robot = loadRobot();
end

function updateRobot(R, q, quat, pB)
    Tb = [quat2rotm(quat(:)'), pB(:); 0 0 0 1];
    R.hb.Matrix = Tb;
    for i = 1:4
        R.hl(i).Matrix = Tb * getTransform(R.robot, q, sprintf('link%d', i));
    end
    R.he.Matrix = Tb * getTransform(R.robot, q, 'ee_link');
end

function ghostBase(ax, th)
    c = [-0.5 -0.5; 0.5 -0.5; 0.5 0.5; -0.5 0.5; -0.5 -0.5];
    plot3(ax, c(:, 1), c(:, 2), 0.5 * ones(5, 1), ':', 'Color', th.muted, 'LineWidth', 1.3);
    plot3(ax, c(:, 1), c(:, 2), -0.5 * ones(5, 1), ':', 'Color', [th.muted 0.5], 'LineWidth', 1.0);
end

function legendRow(ov, th, x, y, labels, cols, styles)
    for i = 1:numel(labels)
        plot(ov, x + [0 0.028], [y y], styles{i}, 'Color', cols{i}, 'LineWidth', 2);
        h = text(ov, x + 0.035, y, labels{i}, 'Color', th.ink, 'FontSize', 10.5, 'FontName', th.font, ...
            'VerticalAlignment', 'middle', 'Interpreter', 'latex');
        x = h.Extent(1) + h.Extent(3) + 0.028;
    end
end

function frames = renderEpisode(fig, e, preview, updateFcn)
    stride = 4;                                   % 0.04 s je Bild -> Echtzeit bei 25 fps
    ks = unique([1:stride:numel(e.t), numel(e.t)]);
    if preview, ks = round(numel(e.t) * 0.55); end
    frames = cell(numel(ks), 1);
    for i = 1:numel(ks)
        updateFcn(ks(i));
        drawnow;
        frames{i} = grab(fig);
    end
end

function finish(frames, base, preview, holdSec)
    if preview
        imwrite(frames{end}, base + "_preview.png");
        fprintf('[makeReadmeMedia] Vorschau -> %s_preview.png\n', base);
        return;
    end
    writeGif(frames, base + ".gif", 0.04, holdSec);
    writeMp4(frames, base + ".mp4", 25, holdSec);
end

% =============================================================================
%  Ausgabe
% =============================================================================

function saveFig(fig, opt, name, mode)
    file = fullfile(opt.OutDir, name + "_" + mode + ".png");
    exportgraphics(fig, file, 'Resolution', 150, 'BackgroundColor', 'current', 'Padding', 12);
    close(fig);
    fprintf('[makeReadmeMedia] %s\n', file);
end

function img = grab(fig)
    fr = getframe(fig);
    img = fr.cdata;
end

function writeGif(frames, file, dt, holdSec)
    % gemeinsame Farbtabelle aus einigen Bildern, ohne Dithering (kleine Dateien)
    smp = frames(unique(round(linspace(1, numel(frames), 8))));
    [~, map] = rgb2ind(cat(1, smp{:}), 128, 'nodither');
    for i = 1:numel(frames)
        A = rgb2ind(frames{i}, map, 'nodither');
        d = dt;
        if i == numel(frames), d = holdSec; end
        if i == 1
            imwrite(A, map, file, 'gif', 'LoopCount', Inf, 'DelayTime', d);
        else
            imwrite(A, map, file, 'gif', 'WriteMode', 'append', 'DelayTime', d);
        end
    end
    s = dir(file);
    fprintf('[makeReadmeMedia] %s (%d Bilder, %.1f MB)\n', file, numel(frames), s.bytes / 2^20);
end

function writeMp4(frames, file, fps, holdSec)
    v = VideoWriter(file, 'MPEG-4');
    v.FrameRate = fps; v.Quality = 95;
    open(v);
    sz = size(frames{1});
    for i = 1:numel(frames)
        writeVideo(v, frames{i}(1:2*floor(sz(1)/2), 1:2*floor(sz(2)/2), :));
    end
    for i = 1:round(holdSec * fps)
        writeVideo(v, frames{end}(1:2*floor(sz(1)/2), 1:2*floor(sz(2)/2), :));
    end
    close(v);
    s = dir(file);
    fprintf('[makeReadmeMedia] %s (%.1f MB)\n', file, s.bytes / 2^20);
end

% =============================================================================
%  Stil und Helfer
% =============================================================================

function th = theme(mode)
    th.font = 'Arial';
    th.mode = mode;
    if mode == "dark"
        th.bg = hex('#0d1117'); th.ink = hex('#e6edf3'); th.ink2 = hex('#b1bac4');
        th.muted = hex('#8b949e'); th.grid = hex('#21262d'); th.axis = hex('#8b949e');
        th.blue = hex('#3987e5'); th.orange = hex('#d95926'); th.ref = hex('#b1bac4');
        th.fail = hex('#6e7681'); th.crit = hex('#e66767');
        th.ramp = [hex('#161b22'); hex('#9ec5f4')];
        th.box = hex('#161b22'); th.boxEdge = hex('#8b949e');
    else
        th.bg = [1 1 1]; th.ink = hex('#1a1a1a'); th.ink2 = hex('#4d4d4d');
        th.muted = hex('#8c8c8c'); th.grid = hex('#e6e6e6'); th.axis = hex('#4d4d4d');
        th.blue = hex('#2a78d6'); th.orange = hex('#eb6834'); th.ref = hex('#4d4d4d');
        th.fail = hex('#b8b8b8'); th.crit = hex('#d03b3b');
        th.ramp = [hex('#f4f8fd'); hex('#104281')];
        th.box = hex('#f6f8fa'); th.boxEdge = hex('#4d4d4d');
    end
    th.base = hex('#d1b25a'); th.baseEdge = hex('#7d6420');
    th.link = hex('#c4c8cf'); th.joint = hex('#3a3f48');
end

function styleAxes(ax, th)
    set(ax, 'Color', th.bg, 'XColor', th.axis, 'YColor', th.axis, 'GridColor', th.grid, ...
        'GridAlpha', 1, 'FontName', th.font, 'FontSize', 10, 'Box', 'on', 'TickDir', 'in', ...
        'LineWidth', 0.7);
    grid(ax, 'on');
    xlabel(ax, 'x (m)', 'Color', th.ink); ylabel(ax, 'y (m)', 'Color', th.ink);
end

function h = tx(ax, x, y, s, th, varargin)
    h = text(ax, x, y, s, 'Color', th.ink, 'FontName', th.font, 'FontSize', 11, varargin{:});
end

function h = tex(ax, x, y, s, th, varargin)
    h = text(ax, x, y, s, 'Color', th.ink, 'Interpreter', 'latex', 'FontSize', 14, varargin{:});
end

function arrowLine(ax, P, col, head)
% Polylinie mit Pfeilspitze am Ende (head = Laenge der Spitze in Dateneinheiten, 0 = ohne).
    plot(ax, P(:, 1), P(:, 2), '-', 'Color', col, 'LineWidth', 1.2);
    if head <= 0, return; end
    d = P(end, :) - P(end - 1, :); d = d / norm(d); nrm = [-d(2) d(1)];
    tip = P(end, :);
    tri = [tip; tip - head * d + 0.45 * head * nrm; tip - head * d - 0.45 * head * nrm];
    patch(ax, tri(:, 1), tri(:, 2), col, 'EdgeColor', 'none');
end

function c = hex(s)
    s = char(s);
    c = double([hex2dec(s(2:3)) hex2dec(s(4:5)) hex2dec(s(6:7))]) / 255;
end

function [V, F] = cubeMesh(h)
    V = h * [-1 -1 -1; 1 -1 -1; 1 1 -1; -1 1 -1; -1 -1 1; 1 -1 1; 1 1 1; -1 1 1];
    F = [1 2 3 4; 5 6 7 8; 1 2 6 5; 2 3 7 6; 3 4 8 7; 4 1 5 8];
end

function y = yawOf(quat)
    y = 2 * atan2(quat(:, 4), quat(:, 1));
end

function e = pickMedian(ep, config)
    E = ep([ep.config] == config & [ep.success]);
    k2 = [E.K2run];
    [~, i] = min(abs(k2 - median(k2)));
    e = E(i);
end

function c = configOrder()
    c = ["PPO_optimized","TRPO_default","SAC_default","TD3_default","DDPG_default","PPO_default","PG_default"];
end

function s = configLabel(c)
    s = strrep(c, "_default", "");
    s = strrep(s, "PPO_optimized", "PPO (tuned)");
end

function robot = loadRobot()
    persistent r
    if isempty(r)
        r = importrobot(fullfile(projectRoot(), 'SpaceRobot.urdf'), 'DataFormat', 'column');
    end
    robot = r;
end

function p = projectRoot()
    p = fileparts(fileparts(fileparts(mfilename('fullpath'))));
end

function [t, x] = sig(lo, name)
    v = lo.getElement(name).Values;
    t = v.Time(:);
    x = squeeze(v.Data);
    if size(x, 1) ~= numel(t), x = x.'; end
end
