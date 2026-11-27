import React, { useState } from 'react';
import type { ConvInspection, ConvLessonSettings } from './convLesson';
import { formatLessonValue } from './layerLessons';
import type { LessonTensor } from './layerLessons';

function isBelowMapPrecision(value: number, scale: number) {
  return Math.abs(value) <= 4 * Number.EPSILON * scale;
}

function signedColor(value: number, scale: number) {
  if (isBelowMapPrecision(value, scale)) return undefined;
  const intensity = 0.22 + 0.66 * Math.sqrt(Math.abs(value) / scale);
  const hue = value > 0 ? '217, 91, 64' : '54, 128, 228';
  return `rgba(${hue}, ${intensity})`;
}

function mapValue(value: number, scale: number) {
  if (value !== 0 && isBelowMapPrecision(value, scale)) return '≈0';
  const text = formatLessonValue(value);
  return text.length <= 5 ? text : formatLessonValue(Number(value.toPrecision(3)));
}

function gridColumns(columns: number) {
  return { gridTemplateColumns: `repeat(${columns}, minmax(0, 1fr))` };
}

function CalculationMatrix({ title, tensor, activeTerm, onTerm }: {
  title: string;
  tensor: LessonTensor;
  activeTerm: number | null;
  onTerm: (index: number | null) => void;
}) {
  const columns = tensor.values.length / tensor.rows;
  return <div className="conv-matrix">
    <h4>{title}</h4>
    <div className="conv-matrix-grid" style={gridColumns(columns)}>
      {tensor.values.map((value, index) => {
        const padded = tensor.paddedCells?.includes(index);
        const text = formatLessonValue(value);
        return <button
          type="button"
          className={`conv-matrix-cell${padded ? ' is-padding' : ''}${activeTerm === index ? ' is-linked' : ''}`}
          aria-label={`${title}, row ${Math.floor(index / columns) + 1}, column ${index % columns + 1}: ${text}${padded ? ', zero padding' : ''}`}
          title={padded ? 'Zero padding' : String(value)}
          onPointerEnter={() => onTerm(index)}
          onPointerLeave={() => onTerm(null)}
          onFocus={() => onTerm(index)}
          onBlur={() => onTerm(null)}
          onClick={() => onTerm(index)}
          key={index}
        >{text}</button>;
      })}
    </div>
  </div>;
}

export default function ConvScan({ settings, inspection, input, inputChannel, output, outputChannel, activeIndex, written, onInspect, onPreview }: {
  settings: ConvLessonSettings;
  inspection: ConvInspection;
  input: number[];
  inputChannel: number;
  output: LessonTensor;
  outputChannel: number;
  activeIndex: number;
  written: number;
  onInspect: (index: number) => void;
  onPreview: (index: number | null) => void;
}) {
  const [term, setTerm] = useState<number | null>(null);
  const channelIndex = inspection.perChannel.findIndex(({ channel }) => channel === inputChannel);
  const { patch, filter, products } = inspection.perChannel[channelIndex];
  const activeTerm = term !== null && term < patch.values.length ? term : null;
  const { inputHeight, inputWidth, kernelHeight, kernelWidth, padTop, padRight, padBottom, padLeft } = settings;
  const inputRows = inputHeight + padTop + padBottom;
  const inputColumns = inputWidth + padLeft + padRight;
  const top = inspection.inputRow + padTop;
  const left = inspection.inputColumn + padLeft;
  const inputScale = Math.max(...input.map(Math.abs)) || 1;
  const outputScale = Math.max(...output.values.map(Math.abs)) || 1;
  const outputColumns = output.values.length / output.rows;
  const row = Math.floor(activeIndex / outputColumns);
  const column = activeIndex % outputColumns;
  const linkedInputIndex = activeTerm === null ? -1 :
    (top + Math.floor(activeTerm / kernelWidth)) * inputColumns + left + activeTerm % kernelWidth;
  const showInputNumbers = Math.max(inputRows, inputColumns) <= 14;
  const showOutputNumbers = Math.max(output.rows, outputColumns) <= 14;

  return <div className="conv-scan-board">
    <section className="conv-map-panel" aria-label="Sliding input window">
      <div className="conv-panel-heading"><h3>Input</h3><span>Channel {inputChannel} · {inputRows} × {inputColumns}{inputRows !== inputHeight || inputColumns !== inputWidth ? ' padded' : ''}</span></div>
      <div className="conv-map" style={gridColumns(inputColumns)} role="img" aria-label={`Input channel ${inputChannel}; window starts at row ${inspection.inputRow + 1}, column ${inspection.inputColumn + 1}`}>
        {Array.from({ length: inputRows * inputColumns }, (_, index) => {
          const row = Math.floor(index / inputColumns) - padTop;
          const column = index % inputColumns - padLeft;
          const padded = row < 0 || row >= inputHeight || column < 0 || column >= inputWidth;
          const value = padded ? 0 : input[row * inputWidth + column];
          const level = Math.round(28 + 145 * Math.abs(value) / inputScale);
          return <span
            key={index}
            className={`conv-map-cell${padded ? ' is-padding' : ''}${linkedInputIndex === index ? ' is-linked' : ''}`}
            title={padded ? 'Zero padding' : String(value)}
            style={padded ? undefined : { backgroundColor: `rgb(${level}, ${level + 5}, ${level + 13})`, color: level > 145 ? '#101827' : '#e0e8f6' }}
          >{showInputNumbers ? mapValue(value, inputScale) : ''}</span>;
        })}
        <div className="conv-window-outline" aria-hidden="true"
          data-input-row={inspection.inputRow}
          data-input-column={inspection.inputColumn}
          style={{ top: `${top / inputRows * 100}%`, left: `${left / inputColumns * 100}%`, width: `${kernelWidth / inputColumns * 100}%`, height: `${kernelHeight / inputRows * 100}%` }}
        />
      </div>
    </section>

    <section className="conv-map-panel" aria-label="Convolution output map">
      <div className="conv-panel-heading"><h3>Output</h3><span>Channel {outputChannel} · {output.rows} × {outputColumns}</span></div>
      <div className="conv-map" style={gridColumns(outputColumns)}>
        {output.values.map((value, index) => {
          const revealed = index < written;
          const text = formatLessonValue(value);
          const row = Math.floor(index / outputColumns) + 1;
          const column = index % outputColumns + 1;
          return <button
            className={`conv-map-cell conv-output-cell${revealed ? ' is-written' : ''}${activeIndex === index ? ' is-current' : ''}`}
            key={index}
            type="button"
            aria-current={activeIndex === index ? 'true' : undefined}
            aria-label={`Output row ${row}, column ${column}${revealed ? `: ${text}` : ': pending'}`}
            title={revealed ? String(value) : undefined}
            style={{ backgroundColor: revealed ? signedColor(value, outputScale) : undefined }}
            onPointerEnter={() => onPreview(index)}
            onPointerLeave={() => onPreview(null)}
            onFocus={() => onPreview(index)}
            onBlur={() => onPreview(null)}
            onClick={() => onInspect(index)}
          >{revealed && showOutputNumbers ? mapValue(value, outputScale) : ''}</button>;
        })}
      </div>
      <div className="conv-output-legend"><span className="negative">Negative</span><span className="zero">Zero</span><span className="positive">Positive</span></div>
    </section>

    <section className="conv-calculation" aria-label="Current window calculation">
      <div className="conv-panel-heading">
        <h3>Window calculation</h3><span>Output ({row + 1}, {column + 1})</span>
      </div>
      <div className="conv-calculation-matrices">
        <CalculationMatrix title="Window" tensor={patch} activeTerm={activeTerm} onTerm={setTerm} />
        <span className="conv-math-symbol" aria-label="times">×</span>
        <CalculationMatrix title="Filter" tensor={filter} activeTerm={activeTerm} onTerm={setTerm} />
        <span className="conv-math-symbol" aria-label="equals">=</span>
        <CalculationMatrix title="Products" tensor={products} activeTerm={activeTerm} onTerm={setTerm} />
      </div>
      <div className="conv-window-result">
        <span>{inspection.totals.length === 1 ? 'Sum of products' : `Sum of ${inspection.totals.length} channel totals`}</span>
        <strong title={String(inspection.value)} style={{ backgroundColor: signedColor(inspection.value, outputScale) }}>{formatLessonValue(inspection.value)}</strong>
      </div>
    </section>

    <section className="conv-expanded" aria-label="Expanded sum of products">
      <div className="conv-panel-heading"><h3>Multiply and add</h3><span>Input channel {inputChannel}</span></div>
      <div className="conv-terms">
        {products.values.map((product, index) => <React.Fragment key={index}>
          {index > 0 && <span aria-hidden="true">+</span>}
          <button
            className={`conv-term${activeTerm === index ? ' is-linked' : ''}`}
            type="button"
            onPointerEnter={() => setTerm(index)}
            onPointerLeave={() => setTerm(null)}
            onFocus={() => setTerm(index)}
            onBlur={() => setTerm(null)}
            onClick={() => setTerm(index)}
          >
            {formatLessonValue(patch.values[index])} × {formatLessonValue(filter.values[index])}
            <small>= {formatLessonValue(product)}</small>
          </button>
        </React.Fragment>)}
        <span aria-hidden="true">=</span>
        <strong className="conv-term-total" title={String(inspection.totals[channelIndex])}>{formatLessonValue(inspection.totals[channelIndex])}</strong>
      </div>
      {inspection.totals.length > 1 && <p className="conv-channel-sums">
        Channel totals: {inspection.totals.map(formatLessonValue).join(' + ')} = {formatLessonValue(inspection.value)}
      </p>}
    </section>
  </div>;
}
