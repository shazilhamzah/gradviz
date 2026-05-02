import React, { useEffect, useRef, useState, useCallback } from 'react';
import * as d3 from 'd3';
import { LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer } from 'recharts';

const nodeColor = (grad) => {
    const g = Math.abs(grad);
    if (g > 1.0) return '#ef4444';
    if (g < 0.001) return '#3b82f6';
    return '#22c55e';
};

const post = (url) => fetch(url, { method: 'POST' });

const TrainingView = () => {
    const [lossHistory, setLossHistory] = useState([]);
    const [epoch, setEpoch] = useState(0);
    const [paused, setPaused] = useState(false);
    const [lastOutput, setLastOutput] = useState([]);
    const [stats, setStats] = useState({ healthy: 0, vanishing: 0, exploding: 0 });
    const [selected, setSelected] = useState(null);   // clicked node for surgery
    const [surgeryMsg, setSurgeryMsg] = useState('');
    const [influencePath, setInfluencePath] = useState([]);
    const setInfluenceRef = useRef(null);
    setInfluenceRef.current = setInfluencePath;
    const svgRef = useRef(null);

    const surgery = async (action, factor = 1.0) => {
        if (!selected) return;
        const r = await fetch(`/surgery`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ node_id: selected.id, action, factor }),
        });
        const d = await r.json();
        setSurgeryMsg(`Grad → ${d.new_grad?.toFixed(4) ?? 'N/A'}`);
        setSelected(n => n ? { ...n, grad: d.new_grad } : n);
    };

    const updateGraph = useCallback((graph) => {
        if (!svgRef.current || !graph.nodes.length) return;
        const W = svgRef.current.clientWidth || 700;
        const H = svgRef.current.clientHeight || 440;
        const numLayers = graph.num_layers || 2;
        const svg = d3.select(svgRef.current);
        svg.selectAll('*').remove();

        const defs = svg.append('defs');

        // Arrow marker
        defs.append('marker')
            .attr('id', 'arr').attr('viewBox', '0 -4 8 8')
            .attr('refX', 22).attr('refY', 0).attr('orient', 'auto')
            .attr('markerWidth', 6).attr('markerHeight', 6)
            .append('path').attr('d', 'M0,-4L8,0L0,4').attr('fill', '#64748b');

        // Glow filter for selected nodes
        const filter = defs.append('filter').attr('id', 'glow');
        filter.append('feGaussianBlur').attr('stdDeviation', '3').attr('result', 'blur');
        const merge = filter.append('feMerge');
        merge.append('feMergeNode').attr('in', 'blur');
        merge.append('feMergeNode').attr('in', 'SourceGraphic');

        const g = svg.append('g');
        svg.call(d3.zoom().scaleExtent([0.05, 8]).on('zoom', e => g.attr('transform', e.transform)));

        // Lane backgrounds
        const laneW = W / numLayers;
        const laneColors = ['rgba(99,102,241,0.04)', 'rgba(16,185,129,0.04)'];
        for (let i = 0; i < numLayers; i++) {
            g.append('rect')
                .attr('x', i * laneW + 4).attr('y', 36)
                .attr('width', laneW - 8).attr('height', H - 50)
                .attr('fill', laneColors[i % 2]).attr('rx', 8)
                .attr('stroke', '#1e293b').attr('stroke-width', 1);
            g.append('text')
                .attr('x', i * laneW + laneW / 2).attr('y', 28)
                .attr('text-anchor', 'middle').attr('fill', '#475569')
                .attr('font-size', '10px').attr('font-weight', '700')
                .attr('letter-spacing', '0.08em')
                .text(`LAYER ${i}`);
        }

        const ids = new Set(graph.nodes.map(n => n.id));
        const nodes = graph.nodes.map(d => ({ ...d }));
        const links = graph.edges
            .filter(e => ids.has(e.from) && ids.has(e.to))
            .map(e => ({ source: e.from, target: e.to }));

        const layerX = (layerIdx) => (layerIdx + 0.5) * laneW;

        const sim = d3.forceSimulation(nodes)
            .force('link', d3.forceLink(links).id(d => d.id).distance(65))
            .force('charge', d3.forceManyBody().strength(-180))
            .force('center', d3.forceCenter(W / 2, H / 2))
            .force('collide', d3.forceCollide(28))
            .force('x', d3.forceX(d => layerX(d.layer)).strength(0.7))
            .force('y', d3.forceY(H / 2).strength(0.04));

        // Helper: determine node type from label
        const nodeType = (d) => {
            if (!d.op && d.label) {
                if (d.label.endsWith('b')) return 'bias';
                if (d.label.includes('w')) return 'weight';
                if (d.label.startsWith('x')) return 'input';
            }
            if (d.op) return 'op';
            return 'leaf';
        };

        // Type-based colors (fill)
        const typeFill = (d) => {
            const type = nodeType(d);
            if (type === 'input') return '#0ea5e9';   // sky blue — inputs
            if (type === 'weight') return nodeColor(d.grad); // gradient health color
            if (type === 'bias') return '#a855f7';    // purple — biases
            if (type === 'op') return '#f59e0b';      // amber — operations
            return '#64748b';
        };

        // Edge color by gradient magnitude
        const edgeColor = (d) => {
            const target = d.target;
            const g_abs = target.grad !== undefined ? Math.abs(target.grad) : 0;
            if (g_abs > 1.0) return '#ef4444';
            if (g_abs < 0.001) return '#3b82f6';
            return '#22c55e';
        };

        // Build downstream adjacency: source → [targets]
        const downstreamMap = {};
        links.forEach(l => {
            const sid = typeof l.source === 'object' ? l.source.id : l.source;
            const tid = typeof l.target === 'object' ? l.target.id : l.target;
            if (!downstreamMap[sid]) downstreamMap[sid] = [];
            downstreamMap[sid].push(tid);
        });

        // BFS: get all downstream node IDs from a starting node
        const getDownstream = (startId) => {
            const visited = new Set([startId]);
            const queue = [startId];
            while (queue.length) {
                const cur = queue.shift();
                (downstreamMap[cur] || []).forEach(nid => {
                    if (!visited.has(nid)) { visited.add(nid); queue.push(nid); }
                });
            }
            return visited;
        };

        const link = g.append('g').selectAll('line').data(links).join('line')
            .attr('stroke', edgeColor)
            .attr('stroke-width', d => {
                const g_abs = d.target?.grad !== undefined ? Math.abs(d.target.grad) : 0;
                return Math.min(3, Math.max(1, g_abs * 2 + 0.5));
            })
            .attr('stroke-opacity', 0.7)
            .attr('marker-end', 'url(#arr)');

        const node = g.append('g').selectAll('g').data(nodes).join('g')
            .style('cursor', 'pointer')
            .on('click', (_, d) => {
                setSelected(d);
                // Highlight downstream path
                const downstream = getDownstream(d.id);
                node.style('opacity', n => downstream.has(n.id) ? 1 : 0.15);
                link.style('opacity', l => {
                    const sid = typeof l.source === 'object' ? l.source.id : l.source;
                    return downstream.has(sid) ? 1 : 0.05;
                }).attr('stroke-width', l => {
                    const sid = typeof l.source === 'object' ? l.source.id : l.source;
                    return downstream.has(sid) ? 3 : 0.5;
                });

                // Build plain-English path
                const nodeById = {};
                nodes.forEach(n => { nodeById[n.id] = n; });
                const readablePath = [];
                const seen2 = new Set();
                const q = [d.id];
                seen2.add(d.id);
                while (q.length) {
                    const cur = q.shift();
                    const cn = nodeById[cur];
                    if (!cn) continue;
                    let type = 'Node';
                    if (!cn.op && cn.label) {
                        if (cn.label.endsWith('b')) type = 'Bias';
                        else if (cn.label.includes('w')) type = 'Weight';
                        else if (cn.label.startsWith('x')) type = 'Input';
                    } else if (cn.op) {
                        type = 'Op:' + cn.op;
                    }
                    readablePath.push({ id: cur, label: cn.label || cn.op || '?', type, grad: cn.grad });
                    (downstreamMap[cur] || []).forEach(nid => {
                        if (!seen2.has(nid)) { seen2.add(nid); q.push(nid); }
                    });
                }
                setInfluenceRef.current(readablePath);
            })
            .on('dblclick', () => {
                // Reset all highlights
                node.style('opacity', 1);
                link.style('opacity', 0.7).attr('stroke-width', l => {
                    const g_abs = l.target?.grad !== undefined ? Math.abs(l.target.grad) : 0;
                    return Math.min(3, Math.max(1, g_abs * 2 + 0.5));
                });
            })
            .call(d3.drag()
                .on('start', (e, d) => { if (!e.active) sim.alphaTarget(0.3).restart(); d.fx = d.x; d.fy = d.y; })
                .on('drag', (e, d) => { d.fx = e.x; d.fy = e.y; })
                .on('end', (e, d) => { if (!e.active) sim.alphaTarget(0); d.fx = null; d.fy = null; }));

        // Draw different shapes per type
        node.each(function(d) {
            const sel = d3.select(this);
            const type = nodeType(d);
            const fill = typeFill(d);
            const stroke = '#0f172a';

            if (type === 'op') {
                // Rounded rectangle for ops
                sel.append('rect')
                    .attr('x', -18).attr('y', -12)
                    .attr('width', 36).attr('height', 24)
                    .attr('rx', 6).attr('fill', fill)
                    .attr('stroke', stroke).attr('stroke-width', 2);
            } else if (type === 'bias') {
                // Diamond shape for biases
                sel.append('polygon')
                    .attr('points', '0,-16 16,0 0,16 -16,0')
                    .attr('fill', fill)
                    .attr('stroke', stroke).attr('stroke-width', 2);
            } else {
                // Circle for weights and inputs
                sel.append('circle').attr('r', type === 'input' ? 14 : 16)
                    .attr('fill', fill)
                    .attr('stroke', stroke).attr('stroke-width', 2);
            }
        });

        // Main label (type abbreviation if op, or truncated label)
        node.append('text')
            .text(d => {
                const type = nodeType(d);
                if (type === 'op') return d.op || '?';
                if (type === 'bias') return d.label || 'b';
                if (type === 'input') return d.label || 'x';
                // weight: truncate e.g. L0n1w2 → w2
                const m = (d.label || '').match(/w\d+$/);
                return m ? m[0] : (d.label || '?');
            })
            .attr('text-anchor', 'middle').attr('dy', '-0.1em')
            .attr('fill', d => nodeType(d) === 'op' ? '#1e293b' : '#fff')
            .attr('font-size', '8px').attr('font-weight', 'bold')
            .style('pointer-events', 'none');

        // Grad value below
        node.append('text')
            .text(d => `${d.grad > 0 ? '+' : ''}${d.grad}`)
            .attr('text-anchor', 'middle').attr('dy', '1.3em')
            .attr('fill', '#94a3b8').attr('font-size', '7px')
            .style('pointer-events', 'none');

        node.append('title').text(d => {
            const type = nodeType(d);
            return `[${type.toUpperCase()}] ${d.label || d.op}\ndata: ${d.data}\ngrad: ${d.grad}\nlayer: ${d.layer ?? '—'}`;
        });

        sim.on('tick', () => {
            link.attr('x1', d => d.source.x).attr('y1', d => d.source.y)
                .attr('x2', d => d.target.x).attr('y2', d => d.target.y);
            node.attr('transform', d => `translate(${d.x},${d.y})`);
        });

        // Inline legend (bottom-right of graph area)
        const legend = g.append('g').attr('transform', `translate(${W - 140}, ${H - 90})`);
        const legendItems = [
            { shape: 'circle', color: '#0ea5e9', label: 'Input' },
            { shape: 'circle', color: '#22c55e', label: 'Weight' },
            { shape: 'diamond', color: '#a855f7', label: 'Bias' },
            { shape: 'rect', color: '#f59e0b', label: 'Operation' },
        ];
        legendItems.forEach((item, i) => {
            const row = legend.append('g').attr('transform', `translate(0, ${i * 20})`);
            if (item.shape === 'diamond') {
                row.append('polygon').attr('points', '0,-7 7,0 0,7 -7,0')
                    .attr('fill', item.color).attr('transform', 'translate(8,0)');
            } else if (item.shape === 'rect') {
                row.append('rect').attr('x', 0).attr('y', -7).attr('width', 16).attr('height', 12)
                    .attr('rx', 3).attr('fill', item.color);
            } else {
                row.append('circle').attr('cx', 8).attr('cy', 0).attr('r', 7).attr('fill', item.color);
            }
            row.append('text').attr('x', 22).attr('y', 4)
                .attr('fill', '#94a3b8').attr('font-size', '10px').text(item.label);
        });

        const healthy = nodes.filter(n => Math.abs(n.grad) >= 0.001 && Math.abs(n.grad) <= 1).length;
        const vanishing = nodes.filter(n => Math.abs(n.grad) < 0.001).length;
        const exploding = nodes.filter(n => Math.abs(n.grad) > 1).length;
        setStats({ healthy, vanishing, exploding });
    }, []);

    useEffect(() => {
        const wsProtocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
        const wsUrl = `${wsProtocol}//${window.location.host}/ws/train`;
        const ws = new WebSocket(wsUrl);
        ws.onmessage = (e) => {
            const d = JSON.parse(e.data);
            setEpoch(d.epoch);
            setPaused(d.paused);
            setLastOutput(d.output || []);
            setLossHistory(prev => [...prev, { epoch: d.epoch, loss: d.loss }].slice(-300));
            if (d.graph) updateGraph(d.graph);
        };
        ws.onerror = () => console.error('WS error');
        return () => ws.close();
    }, [updateGraph]);

    return (
        <div className="training-container">
            <div className="header">
                <h2>Live Training</h2>
                <div className="controls-row">
                    <div className="badge">Epoch {epoch}</div>
                    {!paused
                        ? <button className="btn ctrl pause-btn" onClick={() => post('/control/pause')}>⏸ Pause</button>
                        : <>
                            <button className="btn ctrl resume-btn" onClick={() => post('/control/resume')}>▶ Resume</button>
                            <button className="btn ctrl step-btn" onClick={() => post('/control/step')}>⏭ Step</button>
                        </>
                    }
                    {paused && <span className="paused-badge">PAUSED</span>}
                </div>
            </div>

            <div className="main-grid">
                {/* Loss + stats */}
                <div className="chart-panel card">
                    <h3>Loss Curve</h3>
                    <ResponsiveContainer width="100%" height={200}>
                        <LineChart data={lossHistory}>
                            <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                            <XAxis dataKey="epoch" stroke="#475569" tick={{ fontSize: 10 }} />
                            <YAxis stroke="#475569" tick={{ fontSize: 10 }} />
                            <Tooltip contentStyle={{ background: '#0f172a', border: '1px solid #334155', borderRadius: 6 }} />
                            <Line type="monotone" dataKey="loss" stroke="#6366f1" strokeWidth={2.5} dot={false} isAnimationActive={false} />
                        </LineChart>
                    </ResponsiveContainer>
                    <div className="metrics-row">
                        <div className="current-loss">
                            Loss: {lossHistory.length ? lossHistory.at(-1).loss.toFixed(6) : '—'}
                        </div>
                        <div className="current-prediction">
                            Pred: {lastOutput.length ? lastOutput.map(v => v.toFixed(3)).join(', ') : '—'}
                        </div>
                    </div>
                    <div className="grad-legend">
                        <div className="grad-stat green"><span className="count">{stats.healthy}</span><span className="label">Healthy</span></div>
                        <div className="grad-stat blue"><span className="count">{stats.vanishing}</span><span className="label">Vanishing</span></div>
                        <div className="grad-stat red"><span className="count">{stats.exploding}</span><span className="label">Exploding</span></div>
                    </div>

                    {/* Grad Surgery Panel */}
                    {selected && (
                        <div className="surgery-panel">
                            <h4>Grad Surgery</h4>
                            <div className="surgery-info">
                                <span className="srow"><b>Op:</b> {selected.op || 'leaf'}</span>
                                <span className="srow"><b>Label:</b> {selected.label || '—'}</span>
                                <span className="srow"><b>Data:</b> {selected.data}</span>
                                <span className="srow"><b>Grad:</b> {selected.grad}</span>
                            </div>
                            <div className="surgery-btns">
                                <button className="btn surg" onClick={() => surgery('zero')}>Zero Grad</button>
                                <button className="btn surg" onClick={() => surgery('scale', 0.1)}>×0.1</button>
                                <button className="btn surg" onClick={() => surgery('scale', 2.0)}>×2</button>
                                <button className="btn surg" onClick={() => surgery('scale', 10.0)}>×10</button>
                            </div>
                            {surgeryMsg && <div className="surgery-result">{surgeryMsg}</div>}
                            <button className="btn small" onClick={() => { setSelected(null); setSurgeryMsg(''); setInfluencePath([]); }}>✕ Close</button>
                        </div>
                    )}

                    {/* Beginner Influence Path */}
                    {influencePath.length > 0 && (
                        <div className="influence-panel">
                            <div className="influence-header">
                                <span>🔍 Influence Path</span>
                                <span className="hint-inline">Double-click graph to reset</span>
                            </div>
                            <div className="influence-chain">
                                {influencePath.map((step, i) => (
                                    <span key={step.id} className="influence-chain-wrapper">
                                        <span
                                            className={`influence-chip chip-${step.type.toLowerCase().split(':')[0]}`}
                                            title={`grad: ${step.grad}`}
                                        >
                                            <span className="chip-type">{step.type}</span>
                                            <span className="chip-label">{step.label}</span>
                                        </span>
                                        {i < influencePath.length - 1 && <span className="influence-arrow">→</span>}
                                    </span>
                                ))}
                            </div>
                            <p className="influence-note">
                                {influencePath[0]?.type === 'Weight'
                                    ? `"${influencePath[0].label}" is a weight. It scales an input, then flows through ${influencePath.length - 2} operations before reaching Loss.`
                                    : influencePath[0]?.type === 'Bias'
                                    ? `"${influencePath[0].label}" is a bias. It shifts the neuron sum, then flows forward to Loss.`
                                    : `This node flows through ${influencePath.length - 1} steps to reach Loss.`}
                            </p>
                        </div>
                    )}
                </div>

                {/* Graph */}
                <div className="graph-panel card">
                    <h3>Parameter Graph <span className="hint-inline">click node for surgery · scroll to zoom</span></h3>
                    <div className="graph-wrapper">
                        <svg ref={svgRef} width="100%" height="100%"></svg>
                    </div>
                </div>
            </div>
        </div>
    );
};

export default TrainingView;
