const groups = {
  violet: ['Conv', 'ConvTranspose', 'MatMul', 'Gemm', 'Einsum'],
  cyan: ['Relu', 'Sigmoid', 'Tanh', 'LeakyRelu', 'Gelu', 'Softmax', 'LogSoftmax'],
  amber: ['Add', 'Sub', 'Mul', 'Div'],
  green: ['Concat', 'Split', 'Transpose', 'Reshape', 'Flatten', 'Squeeze', 'Unsqueeze', 'Slice', 'Resize'],
  rose: ['MaxPool', 'AveragePool', 'GlobalAveragePool', 'ReduceMax'],
};

const tones = new Map(Object.entries(groups).flatMap(([tone, operators]) =>
  operators.map((operator) => [operator, tone] as const)));

export function operatorTone(operator: string) {
  return tones.get(operator) ?? 'slate';
}

const symbols = new Map([
  ['Conv', '⊞'], ['MatMul', '⊗'], ['Gemm', '⊗'],
  ['Relu', '⌁'], ['Sigmoid', '⌁'], ['Tanh', '⌁'], ['Softmax', 'Σ'], ['LogSoftmax', 'Σ'],
  ['Add', '+'], ['Sub', '−'], ['Mul', '×'], ['Div', '÷'], ['Transpose', '⇄'],
]);

export function operatorSymbol(operator: string) {
  return symbols.get(operator) ?? '◇';
}
