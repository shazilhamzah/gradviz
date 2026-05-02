import React, { useState } from 'react';

const ConfigPanel = ({ onApply }) => {
    const [cfg, setCfg] = useState({
        learning_rate: 0.01,
        epochs: 100,
        graph_depth: 2,
        max_samples: 60,
        dataset: 'iris',
        hidden_size: [4, 4],
    });
    const [saved, setSaved] = useState(false);
    const [archText, setArchText] = useState('4, 4');

    const apply = async () => {
        try {
            await fetch(`/config`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(cfg),
            });
            setSaved(true);
            setTimeout(() => setSaved(false), 1500);
            if (onApply) onApply(); // Trigger WebSocket restart
        } catch (err) {
            console.error("Failed to apply config:", err);
        }
    };

    const upd = (k, v) => setCfg(p => ({ ...p, [k]: v }));

    const handleArchChange = (text) => {
        setArchText(text);
        const vals = text.split(',')
            .map(v => parseInt(v.trim()))
            .filter(v => !isNaN(v) && v > 0);
        if (vals.length > 0) {
            upd('hidden_size', vals);
        }
    };

    return (
        <div className="config-panel card">
            <h3>Training Config</h3>
            <div className="controls">
                <div className="control-item">
                    <label>Dataset</label>
                    <select value={cfg.dataset} onChange={e => upd('dataset', e.target.value)}>
                        <option value="iris">Iris (4-in, 3-class)</option>
                        <option value="diabetes">Diabetes (10-in, regression)</option>
                        <option value="xor">XOR (2-in, binary)</option>
                        <option value="tiny">Tiny (1-in, regression)</option>
                    </select>
                </div>

                <div className="control-item">
                    <label>Architecture (Hidden Nodes)</label>
                    <input 
                        type="text" 
                        placeholder="e.g. 4,4,4"
                        value={archText} 
                        onChange={e => handleArchChange(e.target.value)} 
                    />
                    <p className="hint-inline">Comma separated. Each number is new layer.</p>
                </div>

                <div className="control-item">
                    <div className="label-row"><label>Graph Depth</label><span className="val">{cfg.graph_depth}</span></div>
                    <input type="range" min="1" max="5" value={cfg.graph_depth} onChange={e => upd('graph_depth', +e.target.value)} />
                    <p className="hint-inline">More depth = more intermediate nodes</p>
                </div>

                <div className="control-item">
                    <div className="label-row"><label>Samples</label><span className="val">{cfg.max_samples}</span></div>
                    <input type="range" min="5" max="150" step="5" value={cfg.max_samples} onChange={e => upd('max_samples', +e.target.value)} />
                </div>

                <div className="control-item">
                    <div className="label-row"><label>Epochs</label><span className="val">{cfg.epochs}</span></div>
                    <input type="number" min="1" max="10000" value={cfg.epochs}
                        onChange={e => upd('epochs', parseInt(e.target.value))} />
                </div>

                <div className="control-item">
                    <div className="label-row"><label>Learning Rate</label><span className="val">{cfg.learning_rate}</span></div>
                    <input type="number" step="0.001" min="0.0001" max="1" value={cfg.learning_rate}
                        onChange={e => upd('learning_rate', parseFloat(e.target.value))} />
                </div>
            </div>

            <button className={`btn apply ${saved ? 'saved' : ''}`} onClick={apply}>
                {saved ? 'Saved ✓' : 'Apply & Restart'}
            </button>
        </div>
    );
};

export default ConfigPanel;
