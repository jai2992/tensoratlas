import React from 'react';
import { formatLessonValue, parseLessonValue } from './layerLessons';
import type { LessonTensor } from './layerLessons';

function cellLabel(label: string, index: number, columns: number) {
  return `${label}, row ${Math.floor(index / columns) + 1}, column ${index % columns + 1}`;
}

function TensorLabel({ label, shape }: { label: string; shape: number[] }) {
  return <h3 className="lesson-tensor-label">{label} <span>{shape.join(' × ')}</span></h3>;
}

export function TensorEditor({ label, columns, shape, values, onChange }: {
  label: string; columns: number; shape?: number[]; values: string[]; onChange: (index: number, value: string) => void;
}) {
  return <section className="lesson-tensor" aria-label={label}>
    <TensorLabel label={label} shape={shape ?? [values.length / columns, columns]} />
    <div className="lesson-grid-scroll">
      <div className="lesson-cell-grid" style={{ gridTemplateColumns: `repeat(${columns}, var(--lesson-cell-size))` }}>
        {values.map((value, index) => <input
          className="lesson-cell lesson-cell-editor"
          key={index}
          type="text"
          inputMode="decimal"
          autoComplete="off"
          spellCheck={false}
          aria-label={cellLabel(label, index, columns)}
          aria-invalid={!Number.isFinite(parseLessonValue(value))}
          value={value}
          onChange={(event) => onChange(index, event.target.value)}
        />)}
      </div>
    </div>
  </section>;
}

export function TensorGrid({ tensor, activeCells = [], written = tensor.values.length, onInspect }: {
  tensor: LessonTensor; activeCells?: number[]; written?: number; onInspect?: (index: number) => void;
}) {
  const { label, values, rows, shape } = tensor;
  const columns = values.length / rows;
  return <section className="lesson-tensor" aria-label={label}>
    <TensorLabel label={label} shape={shape ?? [rows, columns]} />
    <div className="lesson-grid-scroll">
      <div className="lesson-cell-grid" style={{ gridTemplateColumns: `repeat(${columns}, minmax(var(--lesson-cell-size), max-content))` }}>
        {values.map((value, index) => {
          const revealed = index < written;
          const active = activeCells.includes(index);
          const display = revealed ? formatLessonValue(value) : '·';
          const className = `lesson-cell ${revealed ? onInspect ? 'is-visible' : '' : 'is-hidden'}${active ? ' is-active' : ''}`;
          return onInspect
            ? <button key={index} className={className} type="button" aria-pressed={active}
                aria-label={`${cellLabel(label, index, columns)}, ${revealed ? display : 'pending'}`}
                onClick={() => onInspect(index)}>{display}</button>
            : <span key={index} className={className} title={String(value)}>{display}</span>;
        })}
      </div>
    </div>
  </section>;
}
