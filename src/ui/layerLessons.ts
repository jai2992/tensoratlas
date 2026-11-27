export type LessonTensor = { label: string; values: number[]; rows: number; paddedCells?: number[]; shape?: number[] };
type SourceCell = { tensor: number; index: number };
export type LessonFrame = { sources: SourceCell[]; equation: string; work?: LessonTensor };
export type LessonResult = { outputs: LessonTensor[]; frames: LessonFrame[] };
export type ActivationGraph =
  | { kind: 'curve'; evaluate: (input: number) => number; ticks: number[] }
  | { kind: 'scores'; logarithmic: boolean };
export type TensorLesson = {
  kind: 'tensor';
  setup?: string;
  graph?: ActivationGraph;
  inputs: LessonTensor[];
  calculate: (inputs: number[][]) => LessonResult;
};

type LayerLesson = TensorLesson | { kind: 'conv' };

export function lessonTensor(label: string, values: number[], rows = 1, shape?: number[]): LessonTensor {
  return { label, values, rows, shape };
}

export function parseLessonValue(text: string): number {
  const value = Number(text.trim().replace(/^−/, '-'));
  return text.trim() && Math.abs(value) <= 1e100 ? value : NaN;
}

export function formatLessonValue(value: number) {
  return String(Number(value.toPrecision(6))).replace(/^-/, '−');
}

const number = formatLessonValue;
const sum = (values: number[]) => values.reduce((total, value) => total + value, 0);
const cells = (tensor: number, indices: number[]): SourceCell[] => indices.map((index) => ({ tensor, index }));
const result = (values: number[], frames: LessonFrame[], rows = 1): LessonResult =>
  ({ outputs: [lessonTensor('Output', values, rows)], frames });

function elementwise(
  expression: (value: number) => string,
  transform: (value: number) => number,
  ticks: number[],
): TensorLesson {
  return {
    kind: 'tensor',
    graph: { kind: 'curve', evaluate: transform, ticks },
    inputs: [lessonTensor('Input', [-3, -1, 0, 1, 3])],
    calculate: ([input]) => result(
      input.map(transform),
      input.map((value, index) => ({ sources: cells(0, [index]), equation: expression(value) })),
    ),
  };
}

function binary(symbol: string, transform: (a: number, b: number) => number): TensorLesson {
  return {
    kind: 'tensor',
    setup: 'Elementwise · matching shapes',
    inputs: [lessonTensor('A', [2, -4, 6, 8], 2), lessonTensor('B', [3, 2, -2, 4], 2)],
    calculate: ([a, b]) => result(
      a.map((value, i) => transform(value, b[i])),
      a.map((value, i) => ({ sources: [...cells(0, [i]), ...cells(1, [i])], equation: `(${number(value)}) ${symbol} (${number(b[i])})` })),
      2,
    ),
  };
}

function rearrange(inputs: LessonTensor[], mapping: SourceCell[][], shapes: number[][], setup: string): TensorLesson {
  return {
    kind: 'tensor', inputs, setup,
    calculate: (values) => ({
      outputs: mapping.map((group, i) => lessonTensor(
        mapping.length === 1 ? 'Output' : `Output ${i + 1}`,
        group.map(({ tensor, index }) => values[tensor][index]),
        shapes[i].length === 1 ? 1 : shapes[i][0],
        shapes[i],
      )),
      frames: mapping.flatMap((group) => group.map(({ tensor, index }) => {
        const input = inputs[tensor];
        const width = input.values.length / input.rows;
        const row = Math.floor(index / width);
        const column = index % width;
        return { sources: [{ tensor, index }], equation: input.shape?.length === 1 ? `${input.label}[${index}]` : `${input.label}[${row}, ${column}]` };
      })),
    }),
  };
}

function normalizeScores(logarithmic: boolean): TensorLesson {
  return {
    kind: 'tensor',
    graph: { kind: 'scores', logarithmic },
    setup: 'Normalize across the score vector',
    inputs: [lessonTensor('Scores', [1, 2, 3, 4])],
    calculate: ([scores]) => {
      const max = Math.max(...scores);
      const indices = scores.map((_, index) => index);
      const shifted = scores.map((score) => score - max);
      const weights = shifted.map(Math.exp);
      const total = sum(weights);
      return result(
        shifted.map((score, i) => logarithmic ? score - Math.log(total) : weights[i] / total),
        scores.map((_, i) => ({
          sources: cells(0, indices),
          equation: logarithmic
            ? `(${number(shifted[i])}) − ln(${number(total)})`
            : `exp(${number(shifted[i])}) ÷ ${number(total)}`,
          work: lessonTensor('Exponential weights after subtracting the maximum', weights),
        })),
      );
    },
  };
}

function reduceWindows(windows: number[][], rows: number, setup: string, average = false): TensorLesson {
  return {
    kind: 'tensor', setup,
    inputs: [lessonTensor('Input', [1, -2, 3, 2, 4, 5, 1, 0, 2, 3, -1, 2, 0, 1, 6, 4], 4)],
    calculate: ([input]) => {
      const patches = windows.map((indices) => indices.map((index) => input[index]));
      return result(
        patches.map((patch) => average ? sum(patch) / patch.length : Math.max(...patch)),
        patches.map((patch, i) => ({
          sources: cells(0, windows[i]),
          equation: average ? `mean(${patch.map(number).join(', ')})` : `max(${patch.map(number).join(', ')})`,
        })),
        rows,
      );
    },
  };
}

function matrixProduct(mode: 'matmul' | 'gemm' | 'einsum'): TensorLesson {
  const affine = mode === 'gemm';
  const transposed = mode !== 'matmul';
  return {
    kind: 'tensor',
    setup: affine ? 'Y = A × Bᵀ + bias · α = β = 1' : transposed ? 'Equation · ik,jk→ij' : 'Y = A × B',
    inputs: [
      lessonTensor('A', [1, 2, 3, -1, 0, 2], 2),
      lessonTensor('B', transposed ? [2, 0, 1, 1, 3, -1] : [2, 1, 0, 3, 1, -1], transposed ? 2 : 3),
      ...(affine ? [lessonTensor('Bias', [1, -2])] : []),
    ],
    calculate: ([a, b, bias]) => {
      const outputs: number[] = [];
      const frames: LessonFrame[] = [];
      for (let row = 0; row < 2; row++) {
        for (let column = 0; column < 2; column++) {
          const aIndices = [0, 1, 2].map((k) => row * 3 + k);
          const bIndices = [0, 1, 2].map((k) => transposed ? column * 3 + k : k * 2 + column);
          const products = aIndices.map((index, k) => a[index] * b[bIndices[k]]);
          outputs.push(sum(products) + (affine ? bias[column] : 0));
          frames.push({
            sources: [...cells(0, aIndices), ...cells(1, bIndices), ...(affine ? cells(2, [column]) : [])],
            equation: aIndices.map((index, k) => `(${number(a[index])} × ${number(b[bIndices[k]])})`).join(' + ')
              + (affine ? ` + (${number(bias[column])})` : ''),
            work: lessonTensor('Products', products),
          });
        }
      }
      return result(outputs, frames, 2);
    },
  };
}

const row = lessonTensor('Input', [1, 2, 3, 4], 1, [4]);
const matrix = lessonTensor('Input', [1, 2, 3, 4, 5, 6], 2);
const poolingWindows = [[0, 1, 4, 5], [2, 3, 6, 7], [8, 9, 12, 13], [10, 11, 14, 15]];

const layerLessons: Record<string, LayerLesson> = {
  Conv: { kind: 'conv' },
  Relu: elementwise((x) => `max(0, ${number(x)})`, (x) => Math.max(0, x), [0, 2, 4, 6]),
  Sigmoid: elementwise((x) => `1 ÷ (1 + exp(−(${number(x)})))`, (x) => 1 / (1 + Math.exp(-x)), [0, 0.25, 0.5, 0.75, 1]),
  Tanh: elementwise((x) => `tanh(${number(x)})`, Math.tanh, [-1, -0.5, 0, 0.5, 1]),
  Identity: elementwise(number, (x) => x, [-6, -3, 0, 3, 6]),
  Add: binary('+', (a, b) => a + b),
  Sub: binary('−', (a, b) => a - b),
  Mul: binary('×', (a, b) => a * b),
  Div: binary('÷', (a, b) => a / b),
  Softmax: normalizeScores(false),
  LogSoftmax: normalizeScores(true),
  Transpose: rearrange([matrix], [cells(0, [0, 3, 1, 4, 2, 5])], [[3, 2]], 'Swap axes · [2, 3] → [3, 2]'),
  Flatten: rearrange([matrix], [cells(0, [0, 1, 2, 3, 4, 5])], [[1, 6]], 'Axis 0 · [2, 3] → [1, 6]'),
  Reshape: rearrange([row], [cells(0, [0, 1, 2, 3])], [[2, 2]], 'Target shape · [4] → [2, 2]'),
  Unsqueeze: rearrange([row], [cells(0, [0, 1, 2, 3])], [[4, 1]], 'Insert axis 1 · [4] → [4, 1]'),
  Squeeze: rearrange([lessonTensor('Input', row.values, 4)], [cells(0, [0, 1, 2, 3])], [[4]], 'Remove axis 1 · [4, 1] → [4]'),
  Slice: rearrange([matrix], [cells(0, [1, 2, 4, 5])], [[2, 2]], 'Axis 1 · start 1 · end 3 (exclusive)'),
  Split: rearrange([matrix], [cells(0, [0, 3]), cells(0, [1, 2, 4, 5])], [[2, 1], [2, 2]], 'Axis 1 · split sizes [1, 2]'),
  Concat: rearrange(
    [lessonTensor('A', [1, 2, 3, 4], 2), lessonTensor('B', [5, 6], 2)],
    [[...cells(0, [0, 1]), ...cells(1, [0]), ...cells(0, [2, 3]), ...cells(1, [1])]],
    [[2, 3]], 'Join columns along axis 1',
  ),
  Resize: rearrange(
    [lessonTensor('Input', row.values, 2)],
    [cells(0, [0, 0, 1, 1, 0, 0, 1, 1, 2, 2, 3, 3, 2, 2, 3, 3])],
    [[4, 4]], 'Nearest neighbor · 2× scale along both axes',
  ),
  MaxPool: reduceWindows(poolingWindows, 2, '2 × 2 window · stride 2 · no padding'),
  AveragePool: reduceWindows(poolingWindows, 2, '2 × 2 window · stride 2 · no padding', true),
  GlobalAveragePool: reduceWindows([poolingWindows.flat()], 1, 'Average the entire spatial plane', true),
  ReduceMax: reduceWindows([[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11], [12, 13, 14, 15]], 4, 'Reduce axis 1 · keepdims = 1'),
  MatMul: matrixProduct('matmul'),
  Gemm: matrixProduct('gemm'),
  Einsum: matrixProduct('einsum'),
};

export function getLayerLesson(operation: string): LayerLesson | undefined {
  return Object.prototype.hasOwnProperty.call(layerLessons, operation) ? layerLessons[operation] : undefined;
}
