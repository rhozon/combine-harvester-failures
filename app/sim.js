/* Interactive part of the combine case. Plain JavaScript + Chart.js, from data.json
   (python -m scripts.export_app). The cab model that runs live is in core.js. */
(function () {
  'use strict';
  var root = document.getElementById('chf-app');
  if (!root || !window.CHF) return;
  var K = window.CHF;
  var SRC = root.getAttribute('data-src') || 'data.json';
  var PT = (document.documentElement.lang || '').toLowerCase().indexOf('pt') === 0 || /[?&]lang=pt/.test(location.search);
  var NA = PT ? 'n/d' : 'n/a';
  var LOC = PT ? 'pt-BR' : 'en-US';
  var COL = { risk: '#c2410c', area: '#1d5fb0', loss: '#b45309', truth: '#111827', est: '#1d5fb0', ok: '#00785a', bad: '#c2410c' };

  var T = PT ? {
    loading: 'Carregando...', failed: 'Não foi possível carregar os dados. Recarregue a página para tentar de novo.',
    tabs: ['Cabine', 'Combinações', 'Decisões', 'Métodos', 'Qualidade do dado'],
    crop: 'Cultura', crops: { soy: 'Soja', corn: 'Milho' }, arch: 'Rotor', archs: ['Axial', 'Tangencial'],
    hour: 'Hora do dia', straw: 'Umidade da palha (%)', green: 'Haste verde (fração)', u: 'Alimentação (fração da capacidade)',
    rpm: 'Rotação do rotor (diferença da recomendada, rpm)', concave: 'Côncavo (diferença da abertura recomendada, mm)',
    cards: ['Risco de embuchar nos próximos 30 min', 'Pressão do rotor', 'Patinação da correia', 'Perda', 'Área por hora', 'Velocidade'],
    units: ['', 'bar', '%', 'sc/ha', 'ha/h', 'km/h'],
    axU: 'Alimentação (fração da capacidade)', axR: 'Risco em 30 min (%)', axA: 'Área (ha/h)', now: 'agora',
    say1: 'Máquina média simulada: classe de potência intermediária, sem desgaste e sem ruído de sensor, com a produtividade média da cultura. A hora sugere a umidade da palha num dia seco típico da janela de colheita; você pode mudar. A combinação plantada no gerador (alimentação acima de 0,9, palha acima de 22% e haste verde acima de 0,2) triplica o risco.',
    scale: 'Escala', scales: ['Aditiva (RERI)', 'Multiplicativa (razão das razões)'], show: 'Mostrar gabarito', hide: 'Esconder gabarito',
    est: 'Estimado (P1)', tru: 'Gabarito', planted: 'par com interação verdadeira', cellT: '{a} com {b}',
    say2: 'Cada célula é um par de sensores medidos na janela anterior: o quanto os dois altos juntos mudam o risco de embuchar nos próximos 30 minutos além da soma (aditiva) ou do produto (multiplicativa) dos efeitos isolados. O gabarito vem de intervenções no gerador. Um par pode somar numa escala e subtrair na outra.',
    axLoss: 'Mudança na perda (sc/ha)', axArea: 'Mudança na área (ha/h)',
    h3: ['Intervenção', 'Embuchamentos por 100 h', 'Horas paradas por 100 h', 'Perda (sc/ha)', 'Área (ha/h)', 'Hectares equivalentes por máquina e safra'],
    h3b: ['Regra', 'Hectares equivalentes por máquina e safra'], kinds: { constant: 'ação fixa', oracle: 'gabarito', estimated: 'estimada' },
    say3: 'Cada ponto é uma intervenção aplicada à frota inteira no gerador, contra a alternativa, com as mesmas sementes: é o gabarito. Para a direita, mais grão perdido; para cima, mais área por hora. Hectares equivalentes descontam da área colhida a perda, convertida em área pela produtividade, e as horas paradas, convertidas pela área nominal por hora.',
    say3b: 'As regras de operação escolhem, a cada dia, entre acelerar, manter alimentação constante e ir com cuidado. A melhor regra de dois níveis sai de uma busca no gerador; a regra estimada é uma árvore de política duplamente robusta ajustada nos dias observados e depois rodada no gerador para receber nota.',
    scen: 'Cenário', h4: ['Método', 'Estimando', 'Viés', 'EP de MC', 'Cobertura de 95%', 'EP de MC', 'REQM', 'Réplicas'],
    estm: { throughput: 'Alimentação 90% contra 70%: embuchamentos por 100 h', review: 'Revisão completa contra parcial: horas paradas por 100 h', cell: 'Efeito da alimentação em {c}, rotor {r}' },
    say4: 'Viés e cobertura em {n} réplicas por cenário, {m} máquinas em cada uma (cenário f: {f}); os métodos pesados (C5 a C7) rodaram em {h} delas. EP de MC é o erro de Monte Carlo da própria medida. Cobertura em verde fica a até dois EP de MC de 95%.',
    mcNone: 'Os resultados do Monte Carlo ainda não estão nos resultados.',
    h5: ['Método', 'ETL cuidadoso', 'ETL descuidado', 'Diferença'],
    say5: 'O mesmo trecho de frota passou pelo ETL duas vezes: com as checagens (duplicatas, relógio, unidades, lacunas) e sem elas. A diferença é o quanto o dado mal tratado move cada estimativa do efeito de ir de 70% para 90% da capacidade, em embuchamentos por 100 horas.',
    qNone: 'A comparação de qualidade do dado ainda não está nos resultados.',
    outside: 'fora da faixa simulada',
    strawOut: 'A umidade típica da palha às {h}h ({v}%) está fora da faixa simulada; o controle para em {lim}%.',
    dl: 'Baixar amostra de 20 máquinas, uma safra (CSV compactado, cerca de 4 MB)'
  } : {
    loading: 'Loading...', failed: 'Could not load the data. Reload the page to try again.',
    tabs: ['Cab', 'Combinations', 'Decisions', 'Methods', 'Data quality'],
    crop: 'Crop', crops: { soy: 'Soybean', corn: 'Corn' }, arch: 'Rotor', archs: ['Axial', 'Tangential'],
    hour: 'Hour of day', straw: 'Straw moisture (%)', green: 'Green stem (share)', u: 'Feed (share of capacity)',
    rpm: 'Rotor speed (difference from recommended, rpm)', concave: 'Concave (difference from recommended gap, mm)',
    cards: ['Risk of plugging in the next 30 min', 'Rotor pressure', 'Belt slip', 'Loss', 'Area per hour', 'Ground speed'],
    units: ['', 'bar', '%', 'sc/ha', 'ha/h', 'km/h'],
    axU: 'Feed (share of capacity)', axR: 'Risk in 30 min (%)', axA: 'Area (ha/h)', now: 'now',
    say1: 'An average simulated machine: middle power class, no wear and no sensor noise, at the crop\'s average yield. The hour suggests the straw moisture on a typical dry day of the harvest window; you can change it. The combination planted in the generator (feed above 0.9, straw above 22% and green stem above 0.2) triples the risk.',
    scale: 'Scale', scales: ['Additive (RERI)', 'Multiplicative (ratio of ratios)'], show: 'Show the truth', hide: 'Hide the truth',
    est: 'Estimated (P1)', tru: 'Truth', planted: 'pair with a true interaction', cellT: '{a} with {b}',
    say2: 'Each cell is a pair of sensors read in the previous window: how much both being high changes the risk of plugging in the next 30 minutes beyond the sum (additive) or the product (multiplicative) of their separate effects. The truth comes from interventions in the generator. A pair can add on one scale and subtract on the other.',
    axLoss: 'Change in loss (sc/ha)', axArea: 'Change in area (ha/h)',
    h3: ['Intervention', 'Plugs per 100 h', 'Hours stopped per 100 h', 'Loss (sc/ha)', 'Area (ha/h)', 'Hectare-equivalents per machine-season'],
    h3b: ['Rule', 'Hectare-equivalents per machine-season'], kinds: { constant: 'fixed action', oracle: 'truth', estimated: 'estimated' },
    say3: 'Each point is one intervention applied to the whole fleet in the generator, against its alternative, with the same seeds: this is the truth. Right means more grain lost, up means more area per hour. Hectare-equivalents take from the area harvested the loss, turned into area by the yield, and the hours stopped, turned into area by the nominal work rate.',
    say3b: 'Operation rules choose, each day, between pushing, a steady feed and a careful one. The best two-level rule comes from a search in the generator; the estimated rule is a doubly robust policy tree fitted on observed days and then run in the generator to be scored.',
    scen: 'Scenario', h4: ['Method', 'Estimand', 'Bias', 'MC SE', '95% coverage', 'MC SE', 'RMSE', 'Replications'],
    estm: { throughput: 'Feed 90% vs 70%: plugs per 100 h', review: 'Full vs partial review: hours stopped per 100 h', cell: 'Feed effect in {c}, {r} rotor' },
    say4: 'Bias and coverage over {n} replications per scenario, {m} machines in each (scenario f: {f}); the heavy methods (C5 to C7) ran on {h} of them. MC SE is the Monte Carlo error of the measure itself. Coverage in green is within two MC SE of 95%.',
    mcNone: 'The Monte Carlo results are not in yet.',
    h5: ['Method', 'Careful ETL', 'Careless ETL', 'Difference'],
    say5: 'The same slice of the fleet went through the ETL twice: with the checks (duplicates, clock, units, gaps) and without them. The difference is how far badly handled data moves each estimate of the effect of going from 70% to 90% of capacity, in plugs per 100 hours.',
    qNone: 'The data-quality comparison is not in the results yet.',
    outside: 'outside the simulated range',
    strawOut: 'The typical straw moisture at {h}h ({v}%) is outside the simulated range; the slider stops at {lim}%.',
    dl: 'Download a sample of 20 machines, one season (gzipped CSV, about 4 MB)'
  };

  function nf(x, d) { if (x === null || x === undefined || !isFinite(x)) return NA; var r = Number(Number(x).toFixed(d || 0)) || 0; return r.toLocaleString(LOC, { minimumFractionDigits: d || 0, maximumFractionDigits: d || 0 }); }
  function pct(x, d) { return nf(100 * x, d) + '%'; }
  function fill(s, o) { return s.replace(/\{(\w+)\}/g, function (_, k) { return o[k]; }); }
  function el(tag, cls, html) { var e = document.createElement(tag); if (cls) e.className = cls; if (html !== undefined && html !== null) e.innerHTML = html; return e; }
  function esc(s) { return String(s).replace(/[&<>"]/g, function (c) { return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]; }); }
  function cards(list) {
    var box = el('div', 'chf-cards');
    list.forEach(function (c) { var d = el('div', 'chf-card'); d.appendChild(el('div', 'chf-card-l', esc(c[0]))); d.appendChild(el('div', 'chf-card-v', c[1])); box.appendChild(d); });
    return box;
  }
  function table(head, rows) {
    var t = el('table', 'chf-table'), tr = el('tr');
    head.forEach(function (h) { tr.appendChild(el('th', null, esc(h))); }); t.appendChild(tr);
    rows.forEach(function (r) { var x = el('tr'); r.forEach(function (v) { x.appendChild(el('td', null, v)); }); t.appendChild(x); });
    var w = el('div', 'chf-scroll'); w.appendChild(t); return w;
  }
  function ctl(label, input) { var w = el('label', 'chf-ctl'); w.appendChild(el('span', null, esc(label))); w.appendChild(input); return w; }
  function select(opts, val) {
    var s = el('select'); opts.forEach(function (o) { var x = el('option', null, esc(o[1])); x.value = o[0]; if (String(o[0]) === String(val)) x.selected = true; s.appendChild(x); });
    return s;
  }
  function range(g, val) { var r = el('input'); r.type = 'range'; r.min = g[0]; r.max = g[1]; r.step = g[2]; r.value = val; return r; }
  var charts = [];
  function chart(box, cfg) { if (!window.Chart) return null; var c = el('canvas'); box.appendChild(c); cfg.options = cfg.options || {}; cfg.options.locale = LOC; var ch = new window.Chart(c, cfg); charts.push(ch); return ch; }

  // ---------------------------------------------------------------- Cab
  function cabTab(D, pane) {
    var par = D.cab, g = par.grid;
    var st = { crop: 'soy', axial: 1, hour: 10, straw: 0, green: 0, u: 0.8, rpm: 0, concave: 0 };
    // The hour suggests a straw moisture; when it falls off the slider the slider stops at the edge and the page says so.
    function strawFor() { st.strawRaw = par.crops[st.crop].straw_by_hour[par.hours.indexOf(st.hour)]; return K.clampToGrid(g, 'straw', st.strawRaw); }
    function shown(x, s) { return (typeof x === 'number' && isFinite(x)) ? s : esc(T.outside); }
    st.straw = strawFor();
    var ctls = el('div', 'chf-ctls');
    var cropS = select([['soy', T.crops.soy], ['corn', T.crops.corn]], st.crop);
    var archS = select([[1, T.archs[0]], [0, T.archs[1]]], st.axial);
    var hourR = range(g.hour, st.hour), strawR = range(g.straw, st.straw), greenR = range(g.green, st.green);
    var uR = range(g.u, st.u), rpmR = range(g.rpm_dev, st.rpm), concR = range(g.concave_dev, st.concave);
    var labels = {};
    [[T.crop, cropS], [T.arch, archS], [T.hour, hourR, 'hour'], [T.straw, strawR, 'straw'], [T.green, greenR, 'green'],
     [T.u, uR, 'u'], [T.rpm, rpmR, 'rpm'], [T.concave, concR, 'concave']].forEach(function (c) {
      var w = ctl(c[0], c[1]); if (c[2]) { labels[c[2]] = el('em', 'chf-val'); w.firstChild.appendChild(labels[c[2]]); } ctls.appendChild(w);
    });
    pane.appendChild(ctls);
    var out = el('div'); pane.appendChild(out);
    var box = el('div', 'chf-chart'); pane.appendChild(box);
    pane.appendChild(el('p', 'chf-say', esc(T.say1)));
    var ch = chart(box, { type: 'line', data: { datasets: [] }, options: { animation: false, maintainAspectRatio: false, parsing: false,
      scales: { x: { type: 'linear', title: { display: true, text: T.axU } }, y: { title: { display: true, text: T.axR }, beginAtZero: true },
        y2: { position: 'right', title: { display: true, text: T.axA }, grid: { drawOnChartArea: false }, beginAtZero: true } },
      plugins: { legend: { position: 'bottom' } } } });
    function point(u) { return K.cab(par, st.crop, !!st.axial, st.straw, st.green, u, st.rpm, st.concave); }
    function draw() {
      var r = point(st.u);
      labels.hour.textContent = ' ' + nf(st.hour) + 'h'; labels.straw.textContent = ' ' + nf(st.straw, 1);
      labels.green.textContent = ' ' + nf(st.green, 2); labels.u.textContent = ' ' + nf(st.u, 2);
      labels.rpm.textContent = ' ' + (st.rpm > 0 ? '+' : '') + nf(st.rpm); labels.concave.textContent = ' ' + (st.concave > 0 ? '+' : '') + nf(st.concave);
      out.innerHTML = '';
      out.appendChild(cards([[T.cards[0], shown(r.risk30, pct(r.risk30, 1))], [T.cards[1], shown(r.pressure, nf(r.pressure) + ' ' + T.units[1])],
        [T.cards[2], shown(r.slip, nf(r.slip, 1) + ' ' + T.units[2])], [T.cards[3], shown(r.loss_sc_ha, nf(r.loss_sc_ha, 2) + ' ' + T.units[3])],
        [T.cards[4], shown(r.area_ha_h, nf(r.area_ha_h, 1) + ' ' + T.units[4])], [T.cards[5], shown(r.speed, nf(r.speed, 1) + ' ' + T.units[5])]]));
      var raw = st.strawRaw;
      if (raw !== null && (typeof raw !== 'number' || !isFinite(raw) || raw < g.straw[0] || raw > g.straw[1]))
        out.appendChild(el('p', 'chf-note', esc(fill(T.strawOut, { h: nf(st.hour), v: nf(raw, 1), lim: nf(st.straw, 1) }))));
      if (!ch) return;
      var xs = []; for (var u = g.u[0]; u <= g.u[1] + 1e-9; u += 0.02) xs.push(Number(u.toFixed(2)));
      ch.data.datasets = [
        { label: T.cards[0], data: xs.map(function (x) { return { x: x, y: 100 * point(x).risk30 }; }), borderColor: COL.risk, pointRadius: 0, yAxisID: 'y' },
        { label: T.cards[4], data: xs.map(function (x) { return { x: x, y: point(x).area_ha_h }; }), borderColor: COL.area, pointRadius: 0, yAxisID: 'y2' },
        { label: T.now, data: [{ x: st.u, y: 100 * r.risk30 }], borderColor: COL.risk, backgroundColor: COL.risk, pointRadius: 5, showLine: false, yAxisID: 'y' }];
      ch.update();
    }
    cropS.onchange = function () { st.crop = cropS.value; st.straw = strawFor(); strawR.value = st.straw; draw(); };
    archS.onchange = function () { st.axial = Number(archS.value); draw(); };
    hourR.oninput = function () { st.hour = K.clampToGrid(g, 'hour', Number(hourR.value)); st.straw = strawFor(); strawR.value = st.straw; draw(); };
    strawR.oninput = function () { st.straw = K.clampToGrid(g, 'straw', Number(strawR.value)); st.strawRaw = null; draw(); };
    greenR.oninput = function () { st.green = K.clampToGrid(g, 'green', Number(greenR.value)); draw(); };
    uR.oninput = function () { st.u = K.clampToGrid(g, 'u', Number(uR.value)); draw(); };
    rpmR.oninput = function () { st.rpm = K.clampToGrid(g, 'rpm_dev', Number(rpmR.value)); draw(); };
    concR.oninput = function () { st.concave = K.clampToGrid(g, 'concave_dev', Number(concR.value)); draw(); };
    draw();
  }

  // ---------------------------------------------------------------- Combinations
  function shade(v, max) {
    if (v === null || v === undefined || !isFinite(v)) return 'transparent';
    var a = Math.min(Math.abs(v) / max, 1);
    return v >= 0 ? 'rgba(194,65,12,' + (0.12 + 0.75 * a).toFixed(3) + ')' : 'rgba(29,95,176,' + (0.12 + 0.75 * a).toFixed(3) + ')';
  }
  function comboTab(D, pane) {
    var E = D.e1, st = { scale: 0, truth: false };
    var btns = el('div', 'chf-btns');
    var scaleS = select([[0, T.scales[0]], [1, T.scales[1]]], 0);
    btns.appendChild(ctl(T.scale, scaleS));
    var tb = el('button', null, esc(T.show)); btns.appendChild(tb);
    pane.appendChild(btns);
    var grid = el('div', 'chf-heat'); pane.appendChild(grid);
    pane.appendChild(el('p', 'chf-note', '<b>●</b> ' + esc(T.planted)));
    pane.appendChild(el('p', 'chf-say', esc(T.say2)));
    function nm(s) { var n = E.names[s]; return n ? n[PT ? 'pt' : 'en'] : s; }
    var by = {}; E.pairs.forEach(function (p) { by[p.a + '|' + p.b] = p; by[p.b + '|' + p.a] = p; });
    function val(p, truth) {
      if (st.scale === 0) return truth ? p.truth_reri : p.est_reri;
      var m = truth ? p.truth_mult : p.est_mult; return (m === null || m === undefined) ? null : Math.log(m);
    }
    function draw() {
      grid.innerHTML = '';
      var vals = E.pairs.map(function (p) { return Math.abs(val(p, st.truth) || 0); });
      var max = Math.max.apply(null, vals.concat([0.05]));
      var t = el('table', 'chf-table chf-heat-t'), head = el('tr'); head.appendChild(el('th'));
      E.sensors.forEach(function (s) { head.appendChild(el('th', 'chf-rot', esc(nm(s)))); }); t.appendChild(head);
      E.sensors.forEach(function (a, i) {
        var tr = el('tr'); tr.appendChild(el('th', null, esc(nm(a))));
        E.sensors.forEach(function (b, j) {
          var td = el('td'); var p = j > i ? by[a + '|' + b] : null;
          if (p) {
            var v = val(p, st.truth); td.style.background = shade(v, max);
            td.innerHTML = (st.scale === 0 ? nf(v, 2) : nf(Math.exp(v), 2)) + (p.planted ? ' <b>●</b>' : '');
            td.title = fill(T.cellT, { a: nm(a), b: nm(b) }) + ': ' + T.est + ' ' + (st.scale === 0 ? nf(p.est_reri, 2) : nf(p.est_mult, 2)) +
              ', ' + T.tru + ' ' + (st.scale === 0 ? nf(p.truth_reri, 2) : nf(p.truth_mult, 2));
          }
          tr.appendChild(td);
        });
        t.appendChild(tr);
      });
      grid.appendChild(t);
      grid.appendChild(el('p', 'chf-note', esc(st.truth ? T.tru : T.est)));
    }
    scaleS.onchange = function () { st.scale = Number(scaleS.value); draw(); };
    tb.onclick = function () { st.truth = !st.truth; tb.textContent = st.truth ? T.hide : T.show; tb.classList.toggle('on', st.truth); draw(); };
    draw();
  }

  // ---------------------------------------------------------------- Decisions
  function decisionsTab(D, pane) {
    var I = D.decisions.interventions, R = D.decisions.rules, L = PT ? 'pt' : 'en';
    var box = el('div', 'chf-chart'); pane.appendChild(box);
    chart(box, { type: 'scatter', data: { datasets: [{ label: T.tabs[2], data: I.map(function (v) { return { x: v.loss_sc_ha, y: v.area_ha_h, name: v.label[L] }; }),
      backgroundColor: 'rgba(29,95,176,.6)', borderColor: COL.est, pointRadius: 6 }] },
      options: { animation: false, maintainAspectRatio: false, scales: { x: { title: { display: true, text: T.axLoss } }, y: { title: { display: true, text: T.axArea } } },
        plugins: { legend: { display: false }, tooltip: { callbacks: { label: function (c) { return c.raw.name + ': ' + nf(c.raw.x, 2) + ' sc/ha, ' + nf(c.raw.y, 2) + ' ha/h'; } } } } } });
    pane.appendChild(table(T.h3, I.map(function (v) {
      function sg(x, d) { return (x > 0 ? '+' : '') + nf(x, d); }
      return [esc(v.label[L]), sg(v.plugs_per_100h, 2), sg(v.downtime_per_100h, 2), sg(v.loss_sc_ha, 2), sg(v.area_ha_h, 2), sg(v.ha_equiv, 0)];
    })));
    pane.appendChild(el('p', 'chf-say', esc(T.say3)));
    var box2 = el('div', 'chf-chart'); pane.appendChild(box2);
    chart(box2, { type: 'bar', data: { labels: R.map(function (r) { return r.label[L]; }), datasets: [{ data: R.map(function (r) { return r.ha_equiv; }),
      backgroundColor: R.map(function (r) { return r.kind === 'oracle' ? COL.truth : r.kind === 'estimated' ? COL.est : 'rgba(127,127,127,.55)'; }) }] },
      options: { indexAxis: 'y', animation: false, maintainAspectRatio: false, plugins: { legend: { display: false } },
        scales: { x: { title: { display: true, text: T.h3b[1] } } } } });
    pane.appendChild(table(T.h3b, R.map(function (r) {
      return [esc(r.label[L]) + ' <span class="chf-note">(' + esc(T.kinds[r.kind]) + ')</span>' + (r.rule ? '<div class="chf-rule">' + esc(r.rule) + '</div>' : ''), nf(r.ha_equiv, 0)];
    })));
    pane.appendChild(el('p', 'chf-say', esc(T.say3b)));
  }

  // ---------------------------------------------------------------- Methods
  function estName(e) {
    if (T.estm[e]) return T.estm[e];
    var m = /^cell_soy(\d)_axial(\d)$/.exec(e || '');
    if (!m) return e;
    return fill(T.estm.cell, { c: m[1] === '1' ? T.crops.soy.toLowerCase() : T.crops.corn.toLowerCase(), r: (m[2] === '1' ? T.archs[0] : T.archs[1]).toLowerCase() });
  }
  function methodsTab(D, pane) {
    var M = D.methods;
    if (!M.rows.length) { pane.appendChild(el('p', 'chf-note', esc(T.mcNone))); return; }
    var sc = M.scenarios[0];
    var s = select(M.scenarios.map(function (x) { return [x, M.labels[x][PT ? 'pt' : 'en']]; }), sc);
    var c = el('div', 'chf-ctls'); c.appendChild(ctl(T.scen, s)); pane.appendChild(c);
    var out = el('div'); pane.appendChild(out);
    pane.appendChild(el('p', 'chf-say', esc(fill(T.say4, { n: M.reps, m: M.machines, f: M.machines_f === null ? NA : M.machines_f, h: M.heavy_reps }))));
    function draw() {
      out.innerHTML = '';
      var rows = M.rows.filter(function (r) { return r.scenario === sc; });
      out.appendChild(table(T.h4, rows.map(function (r) {
        var ok = r.coverage !== null && Math.abs(r.coverage - 0.95) <= 2 * (r.mcse_coverage || 0);
        var cov = r.coverage === null ? NA : '<span style="color:' + (ok ? COL.ok : COL.bad) + '">' + pct(r.coverage) + '</span>';
        return [esc(r.method), esc(estName(r.estimand)), nf(r.bias, 2), nf(r.mcse_bias, 2), cov, r.coverage === null ? NA : pct(r.mcse_coverage), nf(r.rmse, 2), nf(r.n)];
      })));
    }
    s.onchange = function () { sc = s.value; draw(); };
    draw();
  }

  // ---------------------------------------------------------------- Data quality
  function qualityTab(D, pane) {
    var Q = D.quality;
    if (Q.rows.length) {
      pane.appendChild(table(T.h5, Q.rows.map(function (r) { return [esc(r.method), nf(r.careful, 2), nf(r.careless, 2), (r.diff > 0 ? '+' : '') + nf(r.diff, 2)]; })));
      pane.appendChild(el('p', 'chf-say', esc(T.say5)));
    } else pane.appendChild(el('p', 'chf-note', esc(T.qNone)));
    var a = el('a', 'chf-dl', esc(T.dl)); a.href = new URL(D.sample, new URL(SRC, location.href)).href; a.setAttribute('download', ''); pane.appendChild(a);
  }

  function start(D) {
    root.innerHTML = '';
    var tabs = el('div', 'chf-tabs'), panes = [], bodies = [cabTab, comboTab, decisionsTab, methodsTab, qualityTab];
    root.appendChild(tabs);
    T.tabs.forEach(function (name, i) {
      var b = el('button', i === 0 ? 'on' : null, esc(name)); tabs.appendChild(b);
      var p = el('div', 'chf-pane'); p.style.display = i === 0 ? '' : 'none'; root.appendChild(p); panes.push(p);
      var built = false;
      function show() {
        Array.prototype.forEach.call(tabs.children, function (x) { x.classList.remove('on'); }); b.classList.add('on');
        panes.forEach(function (x) { x.style.display = 'none'; }); p.style.display = '';
        if (!built) { bodies[i](D, p); built = true; }
      }
      b.onclick = show;
      if (i === 0) { bodies[0](D, p); built = true; }
    });
  }

  root.innerHTML = '<p class="chf-note">' + esc(T.loading) + '</p>';
  fetch(SRC).then(function (r) { if (!r.ok) throw new Error(r.status); return r.json(); })
    .then(start).catch(function () { root.innerHTML = '<p class="chf-note">' + esc(T.failed) + '</p>'; });
})();
