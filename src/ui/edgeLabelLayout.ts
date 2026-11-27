import type { XYPosition } from '@xyflow/react';
import { formatShape } from '../math/conv';
import { shortTensorName } from './graphLayout';
import type { FlowEdge, GraphLayout } from './graphLayout';

type Box = XYPosition & { width: number; height: number };
type Segment = { start: XYPosition; end: XYPosition; length: number };
export type EdgeLabelPlacement = { box: Box; anchor: XYPosition; connector: XYPosition };

const labelGap = 6;

function overlaps(a: Box, b: Box) {
  return a.x < b.x + b.width + labelGap && a.x + a.width + labelGap > b.x &&
    a.y < b.y + b.height + labelGap && a.y + a.height + labelGap > b.y;
}

function crossesBox({ start, end }: Segment, box: Box) {
  // Clip the segment's parameter range to the box on each axis.
  let enter = 0;
  let exit = 1;
  for (const axis of ['x', 'y'] as const) {
    const min = box[axis];
    const max = min + (axis === 'x' ? box.width : box.height);
    const delta = end[axis] - start[axis];
    if (!delta) {
      if (start[axis] < min || start[axis] > max) return false;
      continue;
    }
    const first = (min - start[axis]) / delta;
    const last = (max - start[axis]) / delta;
    enter = Math.max(enter, Math.min(first, last));
    exit = Math.min(exit, Math.max(first, last));
    if (enter > exit) return false;
  }
  return true;
}

function nearbyAnchors(segments: Segment[], endpoint: XYPosition) {
  const anchors: { point: XYPosition; vertical: boolean }[] = [];
  let traversed = 0;
  let distance = 12;
  for (const { start, end, length } of segments) {
    const dx = end.x - start.x;
    const dy = end.y - start.y;
    const vertical = Math.abs(dy) >= Math.abs(dx);
    while (distance <= Math.min(156, traversed + length)) {
      const fraction = (distance - traversed) / length;
      anchors.push({ point: { x: start.x + dx * fraction, y: start.y + dy * fraction }, vertical });
      distance += 16;
    }
    traversed += length;
    if (distance > 156) break;
  }
  return anchors.length ? anchors : [{ point: endpoint, vertical: true }];
}

function placeLabel(edge: NonNullable<FlowEdge['data']>, anchors: ReturnType<typeof nearbyAnchors>, obstacles: Box[], wires: Segment[]): EdgeLabelPlacement {
  // Match the card's fixed line height, padding, and separator in styles.css.
  const longest = Math.max(...edge.tensors.map(({ name, shape }) => Math.max([...shortTensorName(name)].length, [...formatShape(shape)].length)));
  const width = Math.min(180, Math.ceil(longest * 5.1) + 14);
  const height = 10 + edge.tensors.length * 22 + (edge.tensors.length - 1) * 9;
  const candidates = anchors.flatMap(({ point: anchor, vertical }) => {
    const { x, y } = anchor;
    const right = { x: x + 8, y: y - height / 2, connector: { x: x + 8, y } };
    const left = { x: x - width - 8, y: y - height / 2, connector: { x: x - 8, y } };
    const above = { x: x - width / 2, y: y - height - 8, connector: { x, y: y - 8 } };
    const below = { x: x - width / 2, y: y + 8, connector: { x, y: y + 8 } };
    return (vertical ? [right, left, above, below] : [above, below, right, left])
      .map(({ x, y, connector }) => ({ box: { x, y, width, height }, anchor, connector }));
  });

  const clear = candidates.filter(({ box }) => !obstacles.some((other) => overlaps(box, other)));
  const clearOfWires = clear.find(({ box }) => !wires.some((wire) => crossesBox(wire, box)));
  if (clearOfWires) return clearOfWires;
  if (clear.length) return clear[0];

  // If the local area is full, keep the callout connected and move it past each obstruction.
  const { box, anchor } = candidates[0];
  box.x = anchor.x + 8;
  box.y = anchor.y - height / 2;
  let collision = obstacles.find((other) => overlaps(box, other));
  while (collision) {
    box.x = collision.x + collision.width + labelGap;
    collision = obstacles.find((other) => overlaps(box, other));
  }
  return { box, anchor, connector: { x: box.x, y: anchor.y } };
}

export function layoutSelectedEdgeLabels(model: GraphLayout, nodeId: string) {
  const obstacles = model.nodes.map(({ position, width, height }) => ({ ...position, width: width ?? 0, height: height ?? 0 }));
  const adjacent = model.edges.flatMap(({ id, source, target, data }) => {
    if (!data || (source !== nodeId && target !== nodeId)) return [];
    const points = source === nodeId ? data.points : [...data.points].reverse();
    const segments = points.slice(1).map((end, index) => {
      const start = points[index];
      return { start, end, length: Math.hypot(end.x - start.x, end.y - start.y) };
    }).filter(({ length }) => length > 0);
    return [{ id, data, segments, endpoint: points[0] }];
  });
  const wires = adjacent.flatMap(({ segments }) => segments);
  const placements = new Map<string, EdgeLabelPlacement>();
  // Short connections have fewer alternatives, so reserve their space first.
  for (const { id, data, anchors } of adjacent.map((edge) => ({
    ...edge, anchors: nearbyAnchors(edge.segments, edge.endpoint),
  })).sort((a, b) => a.anchors.length - b.anchors.length)) {
    const placement = placeLabel(data, anchors, obstacles, wires);
    placements.set(id, placement);
    obstacles.push(placement.box);
  }
  return placements;
}
