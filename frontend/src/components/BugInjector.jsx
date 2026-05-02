import React, { useState } from 'react';

const BugInjector = ({ onReset }) => {
    const [status, setStatus] = useState('Healthy');

    const injectBug = async (type) => {
        try {
            await fetch(`/inject/bug?bug_type=${type}`, {
                method: 'POST'
            });
            setStatus(type === 'none' ? 'Healthy' : `Bug: ${type}`);
            if (type === 'none' && onReset) onReset(); // Restart training on reset
        } catch (err) {
            console.error("Failed to inject bug:", err);
        }
    };

    return (
        <div className="bug-injector card">
            <h3>Diagnostic Tools</h3>
            <div className="status-indicator">
                Current State: <span className={status === 'Healthy' ? 'safe' : 'danger'}>{status}</span>
            </div>
            <div className="button-group">
                <button className="btn reset" onClick={() => injectBug('none')}>Reset System</button>
                <button className="btn bug" onClick={() => injectBug('missing_zero_grad')}>Missing Zero Grad</button>
                <button className="btn bug" onClick={() => injectBug('wrong_activation')}>Wrong Activation</button>
                <button className="btn bug" onClick={() => injectBug('high_lr')}>High Learning Rate</button>
            </div>
            <p className="hint">Inject errors to watch how the autograd engine fails visually.</p>
        </div>
    );
};

export default BugInjector;
