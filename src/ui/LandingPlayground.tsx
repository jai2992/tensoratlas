import React, { useEffect, useState } from 'react';
import { macTerms } from '../math/conv';
import { kernelPresets } from './convLesson';

const inputSize = 5;
const kernelSize = 3;
const outputSize = inputSize - kernelSize + 1;
const positions = Array.from({ length: outputSize ** 2 }, (_, index) => [
  Math.floor(index / outputSize), index % outputSize,
]);
const initialInput = Array.from({ length: inputSize ** 2 }, (_, index) => Number(index % inputSize >= 2));
const filters = kernelPresets.flatMap(({ id, label, weights }) =>
  weights && (id === 'sobel-x' || id === 'sobel-y' || id === 'laplacian') ? [{ id, label, weights }] : [],
);
const convolution = {
  dimensions: 2 as const,
  inputShape: [1, 1, inputSize, inputSize],
  weightShape: [1, 1, kernelSize, kernelSize],
  stride: [1, 1],
  pads: [0, 0, 0, 0],
  dilation: [1, 1],
  groups: 1,
};

export default function LandingPlayground({ active, onOpenExample }: {
  active: boolean;
  onOpenExample: (operation: string, href: string) => void;
}) {
  const [input, setInput] = useState(initialInput);
  const [filterId, setFilterId] = useState<string>(filters[0].id);
  const [step, setStep] = useState(0);
  const [playing, setPlaying] = useState(false);
  const weights = filters.find(({ id }) => id === filterId)?.weights ?? filters[0].weights;
  const [row, column] = positions[step];
  const output = positions.map((position) =>
    macTerms({ ...convolution, weights }, input, 0, position).reduce((sum, term) => sum + term.product, 0),
  );

  useEffect(() => {
    if (!active || !playing) return;
    if (step === positions.length - 1) {
      setPlaying(false);
      return;
    }
    const timer = window.setTimeout(() => setStep(step + 1), 620);
    return () => window.clearTimeout(timer);
  }, [active, playing, step]);

  const selectStep = (next: number) => {
    setPlaying(false);
    setStep(next);
  };

  const togglePlayback = () => {
    if (!playing && step === positions.length - 1) setStep(0);
    setPlaying(!playing);
  };

  const reset = () => {
    selectStep(0);
    setInput(initialInput);
    setFilterId(filters[0].id);
  };

  return <section className="landing-playground" aria-labelledby="landing-playground-title">
    <header className="playground-header">
      <p className="playground-kicker"><span aria-hidden="true" />Convolution playground</p>
      <h2 id="landing-playground-title">How does a filter see an edge?</h2>
      <p>Toggle input cells or switch filters. Play the scan to follow the highlighted window.</p>
    </header>
    <div className="playground-stage">
      <div className="playground-matrices">
        <div className="playground-matrix">
          <h3>Input <small>5 × 5</small></h3>
          <div className="playground-grid playground-grid-input" role="group" aria-label="Editable input">
            {input.map((value, index) => {
              const r = Math.floor(index / inputSize);
              const c = index % inputSize;
              const inWindow = r >= row && r < row + kernelSize && c >= column && c < column + kernelSize;
              return <button key={index} type="button" className="playground-cell" data-filled={Boolean(value)}
                data-window={inWindow} aria-label={`Input row ${r + 1}, column ${c + 1}: ${value}`}
                aria-pressed={Boolean(value)} onClick={() => {
                  setPlaying(false);
                  setInput((values) => values.map((cell, i) => i === index ? 1 - cell : cell));
                }}>{value}</button>;
            })}
            <div className="playground-window" aria-hidden="true"
              style={{ transform: `translate(${column * 100 / kernelSize}%, ${row * 100 / kernelSize}%)` }} />
          </div>
        </div>
        <span className="playground-operation" aria-hidden="true">×</span>
        <div className="playground-matrix">
          <h3>Filter <small>3 × 3</small></h3>
          <div className="playground-grid" role="group" aria-label="Filter weights, row by row">
            {weights.map((weight, index) => <span className="playground-cell" data-filled={weight !== 0} key={index}>{weight}</span>)}
          </div>
        </div>
        <span className="playground-operation" aria-hidden="true">→</span>
        <div className="playground-matrix">
          <h3>Output <small>3 × 3</small></h3>
          <div className="playground-grid playground-grid-output" role="group" aria-label="Select an output cell">
            {output.map((value, index) => <button key={index} type="button" className="playground-cell"
              data-filled={value !== 0} aria-pressed={step === index}
              aria-label={`Output row ${positions[index][0] + 1}, column ${positions[index][1] + 1}: ${value}`}
              onClick={() => selectStep(index)}>{value}</button>)}
          </div>
        </div>
      </div>
      <div className="playground-readout">
        <span>Window {step + 1} of {positions.length}</span>
        <span>Sum of products <strong>{output[step]}</strong></span>
      </div>
    </div>
    <div className="playground-controls">
      <label className="playground-filter">Filter
        <select value={filterId} onChange={(event) => {
          setPlaying(false);
          setFilterId(event.target.value);
        }}>
          {filters.map(({ id, label }) => <option value={id} key={id}>{label}</option>)}
        </select>
      </label>
      <button type="button" className="button button-outline playground-play" onClick={togglePlayback}>
        <span aria-hidden="true">{playing ? 'Ⅱ' : '▶'}</span>{playing ? 'Pause' : 'Play scan'}
      </button>
      <button type="button" className="playground-reset" onClick={reset}>Reset</button>
    </div>
    <footer className="playground-footer">
      <span>Stride 1 · No padding</span>
      <a href="?example=Conv" onClick={(event) => {
        if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
        event.preventDefault();
        setPlaying(false);
        onOpenExample('Conv', event.currentTarget.href);
      }}>Full simulation</a>
    </footer>
  </section>;
}
