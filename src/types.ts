export type TensorShape = number[];

export interface TensorMeta {
  name: string;
  shape?: TensorShape;
  dataType?: number;
}

export interface ModelNode {
  id: number;
  name: string;
  opType: string;
  inputs: string[];
  outputs: string[];
  attributes: Record<string, number | number[] | string>;
  inputShapes: (TensorShape | undefined)[];
  outputShapes: (TensorShape | undefined)[];
  weightShape?: TensorShape;
  weightName?: string;
  biasName?: string;
}

export interface ModelGraph {
  name: string;
  metadata?: {
    producer?: string;
    producerVersion?: string;
    domain?: string;
    modelVersion?: number;
    irVersion?: number;
    opsets?: { domain: string; version: number }[];
    synthetic?: boolean;
  };
  nodes: ModelNode[];
  inputs: TensorMeta[];
  outputs: TensorMeta[];
  initializers: TensorMeta[];
  byteLength: number;
}

export interface ConvSpec {
  dimensions: 1 | 2;
  inputShape: TensorShape;
  weights: Float32Array;
  weightShape: TensorShape;
  bias?: Float32Array;
  stride: number[];
  pads: number[];
  dilation: number[];
  groups: number;
  selectedOutputChannel?: number;
}
