import React, { ChangeEvent, DragEvent, lazy, Suspense, useCallback, useEffect, useMemo, useRef, useState } from 'react';
import type { ModelGraph, ModelNode } from '../types';
import { formatShape } from '../math/conv';
import FloatingPanel from './FloatingPanel';
import LandingPlayground from './LandingPlayground';
import { getLayerLesson } from './layerLessons';
import { operatorSymbol, operatorTone } from './operatorAppearance';

const ModelGraphCanvas = lazy(() => import('./ModelGraphCanvas'));
const SampleGraphPreview = lazy(() => import('./ModelGraphCanvas').then(({ SampleGraphPreview }) => ({ default: SampleGraphPreview })));

type WorkerReply = { type: string; graph?: ModelGraph; message?: string; tensorName?: string; values?: string[]; total?: number; offset?: number };
const ungrouped = '/';

function modelGroup(name: string) {
  const scopes = name.split('/').filter(Boolean).slice(0, -1);
  return scopes.find((scope) => /^model\.\d+$/.test(scope)) ?? scopes[0] ?? ungrouped;
}

function createSampleGraph(): ModelGraph {
  const shapes: Record<string, number[]> = { input: [1, 3, 32, 32], conv1: [1, 16, 32, 32], relu1: [1, 16, 32, 32], pool: [1, 16, 16, 16], conv2: [1, 32, 16, 16], relu2: [1, 32, 16, 16], flatten: [1, 8192], logits: [1, 10], output: [1, 10] };
  const initializerShapes: Record<string, number[]> = { 'conv1.weight': [16, 3, 3, 3], 'conv1.bias': [16], 'conv2.weight': [32, 16, 3, 3], 'conv2.bias': [32], 'classifier.weight': [10, 8192], 'classifier.bias': [10] };
  const definition: [string, string, string, string[], string[], Record<string, number | number[] | string>][] = [
    ['Conv_0', 'Conv', 'input', ['input', 'conv1.weight', 'conv1.bias'], ['conv1'], { kernel_shape: [3, 3], pads: [1, 1, 1, 1], strides: [1, 1], group: 1 }],
    ['Relu_1', 'Relu', 'conv1', ['conv1'], ['relu1'], {}],
    ['MaxPool_2', 'MaxPool', 'relu1', ['relu1'], ['pool'], { kernel_shape: [2, 2], strides: [2, 2] }],
    ['Conv_3', 'Conv', 'pool', ['pool', 'conv2.weight', 'conv2.bias'], ['conv2'], { kernel_shape: [3, 3], pads: [1, 1, 1, 1], strides: [1, 1], group: 1 }],
    ['Relu_4', 'Relu', 'conv2', ['conv2'], ['relu2'], {}],
    ['Flatten_5', 'Flatten', 'relu2', ['relu2'], ['flatten'], { axis: 1 }],
    ['Gemm_6', 'Gemm', 'flatten', ['flatten', 'classifier.weight', 'classifier.bias'], ['logits'], { alpha: 1, beta: 1, transB: 1 }],
    ['Softmax_7', 'Softmax', 'logits', ['logits'], ['output'], { axis: 1 }],
  ];
  const nodes: ModelNode[] = definition.map(([name, opType, inputKey, inputs, outputs, attributes], id) => ({
    id, name, opType, inputs, outputs, attributes,
    inputShapes: inputs.map((tensor) => shapes[tensor] || initializerShapes[tensor] || shapes[inputKey]),
    outputShapes: outputs.map((tensor) => shapes[tensor]),
    weightShape: opType === 'Conv' ? (id === 0 ? [16, 3, 3, 3] : [32, 16, 3, 3]) : undefined,
    weightName: inputs[1]?.endsWith('.weight') ? inputs[1] : undefined,
    biasName: inputs[2]?.endsWith('.bias') ? inputs[2] : undefined,
  }));
  return {
    name: 'Tiny CNN · built-in example',
    metadata: { producer: 'Tensor Atlas', producerVersion: 'Built-in demo', synthetic: true, opsets: [{ domain: 'ai.onnx', version: 18 }] },
    nodes,
    inputs: [{ name: 'input', shape: shapes.input, dataType: 1 }],
    outputs: [{ name: 'output', shape: shapes.output, dataType: 1 }],
    initializers: [
      { name: 'conv1.weight', shape: [16, 3, 3, 3], dataType: 1 }, { name: 'conv1.bias', shape: [16], dataType: 1 },
      { name: 'conv2.weight', shape: [32, 16, 3, 3], dataType: 1 }, { name: 'conv2.bias', shape: [32], dataType: 1 },
      { name: 'classifier.weight', shape: [10, 8192], dataType: 1 }, { name: 'classifier.bias', shape: [10], dataType: 1 },
    ],
    byteLength: 0,
  };
}

const sampleGraph = createSampleGraph();

function App({ active, onOpenExample, guided = false }: { guided?: boolean; active: boolean; onOpenExample: (operation: string, href: string) => void }) {
  const workerRef = useRef<Worker | null>(null);
  const [graph, setGraph] = useState<ModelGraph | null>(guided ? sampleGraph : null);
  const [fileName, setFileName] = useState(guided ? sampleGraph.name : '');
  const [selected, setSelected] = useState<ModelNode | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const [search, setSearch] = useState('');
  const [searchMinimized, setSearchMinimized] = useState(false);
  const searchInputRef = useRef<HTMLInputElement>(null);
  const [modelFilter, setModelFilter] = useState('');
  const [focusRequest, setFocusRequest] = useState({ nodeId: -1, nonce: 0 });
  const [preview, setPreview] = useState<{ name: string; values: string[]; total: number; offset: number } | null>(null);
  const [previewError, setPreviewError] = useState('');
  const [previewLoading, setPreviewLoading] = useState(false);
  const openSearch = useCallback(() => {
    setSearchMinimized(false);
    window.requestAnimationFrame(() => searchInputRef.current?.focus());
  }, []);

  useEffect(() => {
    const worker = new Worker(new URL('../onnx/onnx.worker.ts', import.meta.url), { type: 'module' });
    workerRef.current = worker;
    worker.onmessage = (event: MessageEvent<WorkerReply>) => {
      const reply = event.data;
      if (reply.type === 'parsed' && reply.graph) {
        setGraph(reply.graph);
        setSelected(null);
        setPreview(null);
        setPreviewLoading(false);
        setLoading(false);
      } else if (reply.type === 'error') {
        setError(reply.message || 'Unable to parse this ONNX model.');
        setLoading(false);
      } else if (reply.type === 'tensor-preview' && reply.values && reply.tensorName) {
        setPreview({ name: reply.tensorName, values: reply.values, total: reply.total || 0, offset: reply.offset || 0 });
        setPreviewLoading(false);
        setPreviewError('');
      } else if (reply.type === 'tensor-preview-error') {
        setPreviewLoading(false);
        setPreviewError(reply.message || 'This tensor preview is unavailable.');
      }
    };
    return () => worker.terminate();
  }, []);

  useEffect(() => {
    if (!active) return;
    const onKeyDown = (event: KeyboardEvent) => {
      const target = event.target as HTMLElement | null;
      const editing = target && ['INPUT', 'TEXTAREA', 'SELECT'].includes(target.tagName);
      if (event.key === 'Escape' && selected) setSelected(null);
      if ((event.key === '/' || ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === 'k')) && !editing && graph) {
        event.preventDefault();
        openSearch();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [active, selected, graph, openSearch]);

  const acceptFile = async (file?: File) => {
    setError('');
    setPreviewError('');
    if (!file) return;
    if (!file.name.toLowerCase().endsWith('.onnx')) { setError('Choose a model with the .onnx file extension.'); return; }
    if (!workerRef.current) { setError('The model parser is still starting. Try again in a moment.'); return; }
    setGraph(null); setSelected(null); setPreview(null); setPreviewLoading(false); setFileName(file.name); setLoading(true);
    setModelFilter('');
    try {
      const buffer = await file.arrayBuffer();
      workerRef.current.postMessage({ type: 'parse', buffer }, [buffer]);
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Unable to read this model.');
      setLoading(false);
    }
  };
  const onInput = (event: ChangeEvent<HTMLInputElement>) => { void acceptFile(event.target.files?.[0]); event.target.value = ''; };
  const onDrop = (event: DragEvent<HTMLDivElement>) => { event.preventDefault(); void acceptFile(event.dataTransfer.files?.[0]); };

  const openSample = () => {
    setGraph(sampleGraph); setFileName(sampleGraph.name); setSelected(null); setPreview(null); setPreviewLoading(false); setPreviewError(''); setError('');
    setSearch(''); setModelFilter(''); setFocusRequest({ nodeId: -1, nonce: 0 });
    window.scrollTo(0, 0);
  };
  const requestPreview = (name: string, offset = 0) => {
    if (!workerRef.current || !graph || graph.metadata?.synthetic) {
      setPreviewError('The built-in example shows tensor shapes only. Load an ONNX file to inspect stored values.'); return;
    }
    setPreview((current) => current?.name === name ? current : null);
    setPreviewLoading(true); setPreviewError('');
    workerRef.current.postMessage({ type: 'tensor-preview', tensorName: name, offset, limit: 32 });
  };

  const modelGroups = useMemo(() => {
    const groups = new Set(graph?.nodes.map((node) => modelGroup(node.name)));
    const hasUngrouped = groups.delete(ungrouped);
    const sorted = Array.from(groups).sort((a, b) => a.localeCompare(b, undefined, { numeric: true }));
    if (sorted.length && hasUngrouped) sorted.push(ungrouped);
    return sorted;
  }, [graph]);
  const query = search.trim().toLowerCase();
  const hasActiveFilter = Boolean(query || modelFilter);
  const matches = useMemo(() => graph ? graph.nodes.filter((node) => {
    const searchable = `${node.name} ${node.opType} ${node.inputs.join(' ')} ${node.outputs.join(' ')}`.toLowerCase();
    return (!query || searchable.includes(query)) && (!modelFilter || modelGroup(node.name) === modelFilter);
  }) : [], [graph, query, modelFilter]);
  const visibleNodeIds = useMemo(() => new Set(matches.map((node) => node.id)), [matches]);
  const initializerNames = useMemo(() => new Set(graph?.initializers.map((tensor) => tensor.name) || []), [graph]);

  if (!graph || loading) return <UploadScreen onInput={onInput} onDrop={onDrop} onSample={openSample} loading={loading} error={error} active={active} onOpenExample={onOpenExample} />;
  const fetchPreviewPage = (offset: number) => { if (preview) requestPreview(preview.name, offset); };
  const focusNode = (node: ModelNode) => {
    selectNode(node); setFocusRequest((request) => ({ nodeId: node.id, nonce: request.nonce + 1 }));
  };
  const selectNode = (node: ModelNode) => {
    setSelected(node); setPreviewError(''); setPreviewLoading(false);
  };
  return <main className="graph-app-shell" aria-label="Model explorer">
    <section className="graph-workspace" aria-label="Model graph">
      <Suspense fallback={<p className="graph-loading" role="status">Loading graph…</p>}>
        <ModelGraphCanvas graph={graph} selectedId={selected?.id ?? null} visibleNodeIds={visibleNodeIds} focusRequest={focusRequest} onSelect={selectNode} inspector={
          <FloatingPanel id="workspace-inspector" title="Inspector" className="workspace-float-inspector" defaultMinimized={!guided && window.matchMedia('(max-width: 860px)').matches}>
            <aside className="inspector-panel" aria-label={selected ? 'Layer inspector' : 'Model overview'}>
              {selected ? <LayerInspector node={selected} graph={graph} initializerNames={initializerNames} onClose={() => setSelected(null)} onPreview={requestPreview} preview={preview} previewLoading={previewLoading} previewError={previewError} onPreviewPage={fetchPreviewPage} onOpenExample={onOpenExample} /> : <ModelOverview graph={graph} onSelect={focusNode} />}
            </aside>
          </FloatingPanel>
        } />
      </Suspense>
    </section>
    <div className="workspace-float-stack workspace-float-stack-left">
      <FloatingPanel id="workspace-model" title="Model" className="workspace-float-model">
        <header className="topbar graph-topbar">
          <button className="brand" onClick={() => { if (guided) { window.location.assign('../../'); return; } setGraph(null); setSelected(null); setError(''); setSearch(''); setModelFilter(''); }} aria-label="Tensor Atlas home"><span className="brand-mark"><i /><i /><i /><i /></span><span>tensor<span className="brand-accent">atlas</span></span></button>
          <div className="model-pill"><span className="file-glyph" title={graph.metadata?.synthetic ? 'Synthetic built-in example' : 'Parsed locally'}>{graph.metadata?.synthetic ? 'DEMO' : 'ONNX'}</span><span className="model-name" title={fileName}>{fileName}</span></div>
          <div className="top-actions"><label className="button button-outline upload-small">Replace model<input type="file" accept=".onnx,application/onnx" onChange={onInput} /></label></div>
        </header>
      </FloatingPanel>
      {guided && graph === sampleGraph && <FloatingPanel id="graph-walkthrough" title="Walkthrough" className="workspace-float-model">
        <div className="viewer-guide">
          <h1>ONNX graph viewer</h1>
          <p>Search for Conv_0 or select a layer below to follow its output.</p>
          <div className="guide-steps">{sampleGraph.nodes.slice(0, 3).map((node) =>
            <button key={node.id} className="graph-action" aria-pressed={selected?.id === node.id} onClick={() => {
              setSearch(''); focusNode(node);
            }}>{node.name}</button>)}</div>
          {selected?.id === 0 && <p>Inspect conv1.weight in Tensor connections. Each of its 16 filters reads three 3×3 input patches. Follow conv1 to Relu_1.</p>}
          {selected?.id === 1 && <p>Relu_1 keeps the 16 × 32 × 32 feature shape. Follow relu1 to MaxPool_2.</p>}
          {selected?.id === 2 && <p>Pooling moves a 2×2 window by two cells. Its output has 16 channels, each 16×16.</p>}
        </div>
      </FloatingPanel>}
      {error && <div className="inline-error" role="alert">{error}<button onClick={() => setError('')}>Dismiss</button></div>}
      <FloatingPanel id="workspace-search" title="Search and filters" className="workspace-float-search" minimized={searchMinimized}
        restoreIcon={<span className="workspace-search-icon" aria-hidden="true" />}
        onMinimizedChange={(minimized) => { if (minimized) setSearchMinimized(true); else openSearch(); }}>
        <div className="explorer-tools">
          <label className="explorer-search"><span className="workspace-search-icon" aria-hidden="true" /><input ref={searchInputRef} id="layer-search" value={search} onChange={(event) => setSearch(event.target.value)} placeholder="Find a layer, operation, or tensor" aria-label="Find a layer, operation, or tensor"/><kbd>/</kbd></label>
          <label className="filter-select">
            <select value={modelFilter} onChange={(event) => setModelFilter(event.target.value)} aria-label="Filter by model group" disabled={!modelGroups.length}>
              <option value="">All groups</option>
              {modelGroups.map((group) => <option key={group} value={group}>{group === ungrouped ? 'Ungrouped' : group}</option>)}
            </select>
          </label>
          <div className="graph-page-meta" role="group" aria-label="Model statistics">
            <span>{graph.nodes.length} operators</span>
            <span>{graph.initializers.length} initializers</span>
            <span>{formatBytes(graph.byteLength)}</span>
            {hasActiveFilter && <span className="match-count" aria-live="polite">{matches.length} matches</span>}
          </div>
        </div>
        {hasActiveFilter && <div className="search-results" aria-label="Matching layers">{matches.slice(0, 6).map((node) => <button key={node.id} className={selected?.id === node.id ? 'active' : ''} onClick={() => focusNode(node)}><span className={`op-icon ${operatorTone(node.opType)}`}>{operatorSymbol(node.opType)}</span><span><strong>{node.name}</strong><small>{node.opType} · {formatShape(node.outputShapes[0])}</small></span></button>)}{matches.length > 6 && <span className="more-results">+{matches.length - 6} more matches</span>}{matches.length === 0 && <span className="empty-results">No layers match those filters.</span>}</div>}
      </FloatingPanel>
    </div>
  </main>;
}

function UploadScreen({ onInput, onDrop, onSample, loading, error, active, onOpenExample }: {
  onInput: (event: ChangeEvent<HTMLInputElement>) => void;
  onDrop: (event: DragEvent<HTMLDivElement>) => void;
  onSample: () => void;
  loading: boolean;
  error: string;
  active: boolean;
  onOpenExample: (operation: string, href: string) => void;
}) {
  const landingBase = document.body.dataset.lesson === 'viewer' ? '../../' : './';
  const [dragging, setDragging] = useState(false);
  return <main className="landing-shell">
    <header className="landing-topbar">
      <span className="brand"><span className="brand-mark" aria-hidden="true"><i/><i/><i/><i/></span><span>tensor<span className="brand-accent">atlas</span></span></span>
      <span className="private-note"><span aria-hidden="true" /> Your model stays on this device</span>
    </header>
    <div className="landing-content">
      <div className="landing-hero">
        <div className="hero-copy">
          <h1>Explore your<br /> <span>model graph.</span></h1>
          <p className="hero-intro">Trace tensors through an ONNX model, inspect layer parameters, and see how operators transform their inputs.</p>
        </div>
        <div className={`drop-card ${dragging ? 'dragging' : ''}`} aria-busy={loading}
          onDragOver={(event) => { event.preventDefault(); if (!loading) setDragging(true); }}
          onDragLeave={(event) => {
            if (!(event.relatedTarget instanceof Node) || !event.currentTarget.contains(event.relatedTarget)) setDragging(false);
          }}
          onDrop={(event) => {
            event.preventDefault();
            setDragging(false);
            if (!loading) onDrop(event);
          }}>
          <h2>{loading ? 'Reading your model…' : 'Open an ONNX model'}</h2>
          <p>{loading ? 'Parsing layers and tensors in your browser.' : 'Choose a local .onnx file or drop it here.'}</p>
          <div className="landing-upload-actions">
            <label className={`button button-primary upload-cta ${loading ? 'disabled' : ''}`}>
              {loading ? 'Reading model…' : 'Choose ONNX file'}
              <input type="file" accept=".onnx,application/onnx" onChange={onInput} disabled={loading} />
            </label>
            <button className="button button-outline" type="button" onClick={onSample} disabled={loading}>Open sample CNN</button>
          </div>
          {error && <div className="upload-error" role="alert">{error}</div>}
          <p className="landing-format-note">Weight previews require embedded weights.</p>
        </div>
      </div>
      <nav className="lesson-links" aria-label="Interactive lessons">
        <a href={landingBase + "learn/convolution/"}>2D convolution simulator</a>
        <a href={landingBase + "learn/onnx-graph-viewer/"}>ONNX graph viewer</a>
        <a href={landingBase + "learn/convolution-types/"}>Compare convolution types</a>
      </nav>
      <LandingPlayground active={active} lessonHref={landingBase + "learn/convolution/"} />
      <section className="landing-sample" aria-labelledby="landing-sample-title">
        <header className="landing-sample-header">
          <div>
            <h2 id="landing-sample-title">Explore a sample CNN</h2>
            <p>Select any operator to see how it changes the tensor shape.</p>
          </div>
          <button className="button button-outline" type="button" onClick={onSample} disabled={loading}>Open in explorer</button>
        </header>
        <Suspense fallback={<p className="landing-sample-loading" role="status">Loading sample graph…</p>}>
          <SampleGraphPreview graph={sampleGraph} active={active} />
        </Suspense>
      </section>
      <section className="landing-guide" aria-labelledby="landing-guide-title">
        <h2 id="landing-guide-title">Inside the explorer</h2>
        <div className="landing-guide-grid">
          <article>
            <h3>Navigate the graph</h3>
            <p>Search by layer name, operation, or tensor. Filter by model group to jump to a specific layer.</p>
          </article>
          <article>
            <h3>Inspect tensors</h3>
            <p>Check shapes and operator attributes, preview stored weights, and export values as CSV.</p>
          </article>
          <article>
            <h3>Step through the math</h3>
            <p>Edit tensors and see how convolution, pooling, activations, and matrix multiplication compute their outputs.</p>
          </article>
        </div>
      </section>
    </div>
  </main>;
}

function formatBytes(bytes: number): string {
  if (!bytes) return 'Demo model';
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function dataTypeName(dataType?: number): string {
  return ({ 1: 'float32', 2: 'uint8', 3: 'int8', 4: 'uint16', 5: 'int16', 6: 'int32', 7: 'uint32', 9: 'bool', 10: 'float16', 11: 'float64' } as Record<number, string>)[dataType || 0] || 'unknown type';
}

function ModelOverview({ graph, onSelect }: { graph: ModelGraph; onSelect: (node: ModelNode) => void }) {
  const counts = useMemo(() => {
    const result = new Map<string, number>(); graph.nodes.forEach((node) => result.set(node.opType, (result.get(node.opType) || 0) + 1));
    return Array.from(result.entries()).sort((a, b) => b[1] - a[1]);
  }, [graph]);
  return <>
    <header className="inspector-head"><div><span className="inspector-eyebrow">MODEL SUMMARY</span><h2>{graph.name}</h2></div></header>
    <div className="inspector-body">
      <div className="overview-metrics"><div><strong>{graph.nodes.length}</strong><span>Operators</span></div><div><strong>{graph.initializers.length}</strong><span>Initializers</span></div><div><strong>{formatBytes(graph.byteLength)}</strong><span>File size</span></div></div>
      <section className="inspector-section"><h3>OPERATOR MIX</h3><div className="operator-mix">{counts.slice(0, 8).map(([op, count]) => <button key={op} onClick={() => { const node = graph.nodes.find((entry) => entry.opType === op); if (node) onSelect(node); }}><span>{op}</span><strong>{count}</strong></button>)}</div></section>
      <section className="inspector-section"><h3>MODEL INPUTS</h3><TensorMetaList tensors={graph.inputs} /></section>
      <section className="inspector-section"><h3>MODEL OUTPUTS</h3><TensorMetaList tensors={graph.outputs} /></section>
      <section className="inspector-section"><h3>MODEL DETAILS</h3><dl className="metadata-list">
        <div><dt>Producer</dt><dd>{graph.metadata?.producer ? `${graph.metadata.producer}${graph.metadata.producerVersion ? ` ${graph.metadata.producerVersion}` : ''}` : 'Not provided'}</dd></div>
        <div><dt>Domain</dt><dd>{graph.metadata?.domain || 'Not provided'}</dd></div>
        <div><dt>Model version</dt><dd>{graph.metadata?.modelVersion ?? 'Not provided'}</dd></div>
        <div><dt>IR version</dt><dd>{graph.metadata?.irVersion ?? 'Not provided'}</dd></div>
        <div><dt>Opsets</dt><dd>{graph.metadata?.opsets?.length ? graph.metadata.opsets.map((item) => `${item.domain} v${item.version}`).join(', ') : 'Not provided'}</dd></div>
      </dl></section>
      <p className="local-session-note"><span className="ready-dot" /> Model parsed in a local browser worker. File contents are not uploaded.</p>
    </div>
  </>;
}

function TensorMetaList({ tensors }: { tensors: ModelGraph['inputs'] }) {
  if (!tensors.length) return <p className="empty-metadata">None declared</p>;
  return <div className="tensor-meta-list">{tensors.map((tensor) => <div key={tensor.name}><strong title={tensor.name}>{tensor.name}</strong><span>{formatShape(tensor.shape)} · {dataTypeName(tensor.dataType)}</span></div>)}</div>;
}

function LayerInspector({ node, graph, initializerNames, onClose, onPreview, preview, previewLoading, previewError, onPreviewPage, onOpenExample }: {
  node: ModelNode; graph: ModelGraph; initializerNames: Set<string>; onClose: () => void;
  onPreview: (name: string, offset?: number) => void;
  preview: { name: string; values: string[]; total: number; offset: number } | null;
  previewLoading: boolean; previewError: string; onPreviewPage: (offset: number) => void;
  onOpenExample: (operation: string, href: string) => void;
}) {
  const canSimulate = getLayerLesson(node.opType) !== undefined;
  const initializerMeta = new Map(graph.initializers.map((item) => [item.name, item]));
  const attributes = Object.entries(node.attributes);
  const connectedTensors = [
    ...node.inputs.map((name, index) => ({ name, role: 'INPUT', shape: node.inputShapes[index], initializer: initializerNames.has(name) })),
    ...node.outputs.map((name, index) => ({ name, role: 'OUTPUT', shape: node.outputShapes[index], initializer: false })),
  ].filter(({ name }) => name);
  return <div className="inspector-content">
    <header className="inspector-head">
      <div className={`op-icon big ${operatorTone(node.opType)}`} aria-hidden="true">{operatorSymbol(node.opType)}</div>
      <div className="layer-dialog-title-wrap">
        <span className="inspector-eyebrow">Layer {String(node.id + 1).padStart(3, '0')}</span>
        <h2>{node.opType}</h2>
        <p className="inspector-layer-path" title={node.name}>{node.name}</p>
      </div>
      <button className="dialog-close" type="button" onClick={onClose} aria-label="Return to model overview">×</button>
    </header>
    <div className="inspector-body">
      <section className="inspector-section"><h3>Tensor connections</h3><div className="connection-list">{connectedTensors.map((tensor, index) => {
        const meta = initializerMeta.get(tensor.name);
        return <div className="connection-row" key={`${tensor.role}-${index}`}><span className={`connection-dot ${tensor.role === 'OUTPUT' ? 'output' : ''}`} /><div className="connection-main"><small>{tensor.role}{tensor.initializer ? ' · INITIALIZER' : ''}</small><strong title={tensor.name}>{tensor.name}</strong><code>{formatShape(tensor.shape || meta?.shape)}{meta?.dataType ? ` · ${dataTypeName(meta.dataType)}` : ''}</code>{tensor.initializer && !graph.metadata?.synthetic && <button className="preview-link" onClick={() => onPreview(tensor.name)}>Preview stored values <span>→</span></button>}{tensor.initializer && graph.metadata?.synthetic && (tensor.name === 'conv1.weight'
          ? <details className="synthetic-tensor-note"><summary>Illustrative 3×3 kernel</summary><pre>{'−1  −1  −1\n 1   1   1\n 0   0   0'}</pre><span>Example values for one input channel of one filter.</span></details>
          : <span className="synthetic-tensor-note">Synthetic shape only</span>)}</div></div>;
      })}</div></section>
      {attributes.length > 0 && <section className="inspector-section">
        <h3>Attributes</h3>
        <dl className="metadata-list">{attributes.map(([key, value]) => <div key={key}>
          <dt>{key.replace(/_/g, ' ')}</dt>
          <dd>{Array.isArray(value) ? `[${value.join(', ')}]` : String(value)}</dd>
        </div>)}</dl>
      </section>}
      {preview && connectedTensors.some((tensor) => tensor.name === preview.name) && <TensorPreview preview={preview} loading={previewLoading} error={previewError} onPage={onPreviewPage} />}
      {!preview && previewError && <p className="preview-error" role="alert">{previewError}</p>}
      {previewLoading && <p className="preview-loading" aria-live="polite">Loading tensor values…</p>}
    </div>
    {canSimulate && <footer className="inspector-footer"><a
        className="button button-primary inspector-compute-button"
        href={`?${new URLSearchParams({ example: node.opType })}`}
        onClick={(event) => {
          if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
          event.preventDefault();
          onOpenExample(node.opType, event.currentTarget.href);
        }}
      >Open simulation <span aria-hidden="true">→</span></a></footer>}
  </div>;
}

function TensorPreview({ preview, loading, error, onPage }: { preview: { name: string; values: string[]; total: number; offset: number }; loading: boolean; error: string; onPage: (offset: number) => void }) {
  const values = Array.from(preview.values);
  const start = preview.offset;
  const end = start + values.length;
  const downloadPage = () => {
    const csv = `index,value\n${values.map((value, index) => `${start + index},${value}`).join('\n')}`;
    const link = document.createElement('a'); const url = URL.createObjectURL(new Blob([csv], { type: 'text/csv' })); link.href = url; link.download = `${preview.name.replace(/[^a-z0-9_-]+/gi, '_')}-${start}-${Math.max(start, end - 1)}.csv`; link.click(); window.setTimeout(() => URL.revokeObjectURL(url), 1000);
  };
  const copy = async () => { try { await navigator.clipboard?.writeText(values.join(', ')); } catch { /* Clipboard access can be unavailable in local or restricted contexts. */ } };
  return <section className="tensor-preview" aria-label={`Tensor preview for ${preview.name}`}>
    <div className="tensor-preview-head"><div><h3>STORED VALUES</h3><small>{start + 1}–{end} of {preview.total.toLocaleString()}</small></div><div><button onClick={copy} disabled={!values.length}>Copy page</button><button onClick={downloadPage} disabled={!values.length}>CSV page</button></div></div>
    <code className="tensor-values">{values.join(', ') || 'No values in this range'}</code>
    {error && <p className="preview-error" role="alert">{error}</p>}
    <div className="tensor-page-controls"><button onClick={() => onPage(Math.max(0, start - 32))} disabled={start === 0 || loading}>Previous</button><button onClick={() => onPage(start + 32)} disabled={end >= preview.total || loading}>Next 32</button></div>
  </section>;
}

export default App;
