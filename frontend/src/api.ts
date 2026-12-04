import { useCallback, useEffect, useRef, useState } from 'react'
import { ArrowDownToLine, ArrowLeft, ArrowRight, Camera, CircleHelp, Eye, EyeOff, ImagePlus, LoaderCircle, RotateCcw, ScanLine, X } from 'lucide-react'
import { checkReady, segmentImage } from './api'
import type { DetectedObject, Segmentation } from './types'

type View = 'original' | 'detections' | 'masks' | 'isolated' | 'cutout'

const palette = ['#d97b5d', '#688c78', '#6d85b2', '#c49a4f', '#9a78a8', '#54a3a0', '#ba6f87', '#859447']
const maxBytes = 10 * 1024 * 1024
const accepted = ['image/jpeg', 'image/png', 'image/webp']
const colorFor = (id: number) => palette[id % palette.length]
const overlayEdge = 1024
const views: { id: View; label: string }[] = [
  { id: 'original', label: 'Original' },
  { id: 'detections', label: 'Detections' },
  { id: 'masks', label: 'Masks' },
  { id: 'isolated', label: 'Isolated' },
  { id: 'cutout', label: 'No background' },
]

function useBackend() {
  const [state, setState] = useState<'checking' | 'ready' | 'sleeping' | 'offline'>('checking')
  const probe = useCallback(async (retry = false): Promise<boolean> => {
    setState(retry ? 'sleeping' : 'checking')
    const controller = new AbortController()
    const timeout = window.setTimeout(() => controller.abort(), 20_000)
    try {
      await checkReady(controller.signal)
      setState('ready')
      return true
    } catch {
      setState('offline')
      return false
    } finally {
      window.clearTimeout(timeout)
    }
  }, [])
  useEffect(() => { void probe() }, [probe])
  return { state, probe }
}

function App() {
  const backend = useBackend()
  const [entered, setEntered] = useState(false)
  const [file, setFile] = useState<File | null>(null)
  const [source, setSource] = useState('')
  const [result, setResult] = useState<Segmentation | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [activeId, setActiveId] = useState<number | null>(null)
  const [hidden, setHidden] = useState<number[]>([])
  const [mode, setMode] = useState<View>('detections')
  const [drag, setDrag] = useState(false)
  const [cameraOpen, setCameraOpen] = useState(false)
  const picker = useRef<HTMLInputElement>(null)
  const activeObject = result?.objects.find(object => object.id === activeId) ?? null

  const chooseFile = useCallback(async (next: File) => {
    setError('')
    if (!accepted.includes(next.type)) { setError('Choose a JPEG, PNG or WebP image.'); return }
    if (next.size > maxBytes) { setError('This image is larger than 10 MB. Choose a smaller file.'); return }
    try {
      const bitmap = await createImageBitmap(next)
      const pixels = bitmap.width * bitmap.height
      bitmap.close()
      if (pixels > 24_000_000) { setError('This image exceeds the 24 megapixel limit. Choose a smaller image.'); return }
    } catch {
      setError('This image could not be opened. Try another JPEG, PNG or WebP file.')
      return
    }
    setFile(next)
    setSource(URL.createObjectURL(next))
    setResult(null)
    setActiveId(null)
    setHidden([])
    setMode('detections')
  }, [])

  useEffect(() => () => { if (source.startsWith('blob:')) URL.revokeObjectURL(source) }, [source])

  const process = async () => {
    if (!file) return
    setBusy(true)
    setError('')
    try {
      if (backend.state !== 'ready') {
        const ready = await backend.probe(true)
        if (!ready) throw new Error('The model is still waking up or unavailable. Please try again shortly.')
      }
      const next = await segmentImage(file)
      setResult(next)
      setActiveId(next.objects[0]?.id ?? null)
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'Processing failed. Please try again.')
    } finally {
      setBusy(false)
    }
  }

  const reset = () => { setResult(null); setError(''); setFile(null); setSource(''); setActiveId(null); setHidden([]); setMode('detections'); if (picker.current) picker.current.value = '' }

  const visibleIds = result ? result.objects.filter(object => !hidden.includes(object.id)).map(object => object.id) : []
  const cutoutView = mode === 'isolated' || mode === 'cutout'
  const cutoutIds = mode === 'isolated' ? (activeObject ? [activeObject.id] : []) : mode === 'cutout' ? visibleIds : []
  const cutout = useCutout(source, result, cutoutIds, mode === 'isolated')
  const cutoutName = mode === 'isolated' && activeObject ? `visionlab-${activeObject.label.replace(/\s+/g, '-')}-${String(activeObject.id + 1).padStart(2, '0')}.png` : 'visionlab-background-removed.png'
  const viewLabel = views.find(view => view.id === mode)?.label ?? ''

  const exportMasks = async () => {
    if (!result || !source) return
    try {
      saveBlob(await buildMaskExport(source, result, hidden), 'visionlab-segmentation.png')
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : 'The image could not be exported.')
    }
  }

  if (!entered) return <Landing onEnter={() => setEntered(true)} />

  return <main className="app-shell">
    <header className="topbar">
      <a className="wordmark compact" href="#" onClick={event => { event.preventDefault(); reset(); setEntered(false) }}><span className="mark"><ScanLine size={17} strokeWidth={1.7} /></span>visionlab</a>
      <div className="top-meta"><span className={`status-dot ${backend.state}`} /><span>{backend.state === 'ready' ? 'Model ready' : backend.state === 'checking' ? 'Checking service' : 'Service sleeping'}</span><span className="top-divider" /><span className="model-tag">YOLO11n · COCO</span></div>
    </header>

    <section className="workspace">
      {!source ? <UploadZone inputRef={picker} drag={drag} setDrag={setDrag} onFile={chooseFile} onCamera={() => setCameraOpen(true)} onSelect={() => picker.current?.click()} error={error} /> : <>
        <div className="workspace-head">
          <div><div className="eyebrow">IMAGE STUDY {result ? '· RESULTS' : '· NEW'}</div><h1>{result ? 'Segmentation results' : 'Prepare an image'}</h1><p>{result ? `${result.objects.length} ${result.objects.length === 1 ? 'object' : 'objects'} found in ${result.inference_ms.toFixed(0)} ms` : 'Review your image, then run the model to find objects and their masks.'}</p>{error && <div className="workspace-alert"><CircleHelp size={13} />{error}</div>}</div>
          <div className="head-actions"><button className="button quiet" onClick={reset}><RotateCcw size={15} /> Reset</button><button className="button quiet" onClick={() => picker.current?.click()}><ImagePlus size={15} /> Replace image</button><input ref={picker} className="sr-only" type="file" accept="image/jpeg,image/png,image/webp" onChange={event => { const next = event.target.files?.[0]; if (next) chooseFile(next) }} /></div>
        </div>
        <div className={`studio ${result ? 'has-results' : ''}`}>
          <div className="image-column">
            <div className="image-toolbar"><span className="toolbar-label">{file?.name}</span><span className="dimensions">{result ? `${viewLabel} · ${cutoutView && cutout.output ? `${cutout.output.width} × ${cutout.output.height}` : `${result.image.width} × ${result.image.height}`}` : 'Original image'}</span></div>
            <div className={`image-stage ${result && cutoutView ? 'transparent' : ''}`} style={{ aspectRatio: result ? `${result.image.width}/${result.image.height}` : '4/3' }}>
              {!(result && cutoutView) && <img src={source} alt="Uploaded source" />}
              {result && cutoutView && cutout.output && <img src={cutout.output.url} alt={mode === 'isolated' ? 'Isolated object on a transparent background' : 'Image with the background removed'} />}
              {result && mode === 'masks' && <MaskOverlay result={result} activeId={activeId} hidden={hidden} />}
              {result && mode === 'detections' && <BoxOverlay result={result} activeId={activeId} hidden={hidden} onSelect={setActiveId} labeled />}
              {result && cutoutView && cutout.status === 'loading' && <div className="processing"><LoaderCircle className="spin" size={19} /><span>Preparing preview</span></div>}
              {result && cutoutView && cutout.status === 'empty' && <div className="processing"><span>{mode === 'isolated' ? 'Select an object to isolate it.' : 'Show at least one object to keep it.'}</span></div>}
              {result && cutoutView && cutout.status === 'failed' && <div className="processing"><span>This preview could not be created.</span></div>}
              {busy && <div className="processing"><LoaderCircle className="spin" size={19} /><span>Finding objects</span><small>The model is working on your image</small></div>}
              {!result && !busy && <div className="preview-note"><span className="note-pip" /> Source image</div>}
            </div>
            {result && <div className="compare-bar"><div className="segmented-control">{views.map(view => <button key={view.id} className={mode === view.id ? 'selected' : ''} disabled={result.objects.length === 0 && view.id !== 'original' && view.id !== 'detections'} onClick={() => setMode(view.id)}>{view.label}</button>)}</div>{mode === 'masks' && <button className="button download" onClick={() => void exportMasks()}><ArrowDownToLine size={15} /> Export masks</button>}{cutoutView && cutout.output && <a className="button download" href={cutout.output.url} download={cutoutName}><ArrowDownToLine size={15} /> Download PNG</a>}</div>}
            {!result && <div className="source-meta"><span>{file?.type.split('/')[1].toUpperCase()} · {((file?.size || 0) / 1024 / 1024).toFixed(2)} MB</span><span>Private · processed in memory</span></div>}
          </div>
          <aside className="result-panel">
            {!result ? <div className="run-card"><div className="run-symbol"><ScanLine size={18} /></div><h2>Ready to analyze</h2><p>Detect supported objects and generate a separate pixel mask for each instance.</p><button className="button primary full" onClick={() => void process()} disabled={busy || !file}>{busy ? <><LoaderCircle className="spin" size={15} /> Starting model</> : <>Run segmentation <ArrowRight size={15} /></>}</button>{error && <div className="error-box"><CircleHelp size={15} /><span>{error}</span></div>}<div className="run-foot"><span>80 COCO classes</span><span>·</span><span>Instance masks</span></div></div> : <>
              <div className="panel-heading"><div><div className="eyebrow">DETECTIONS</div><h2>Objects <span className="count">{result.objects.length}</span></h2></div><button className="icon-button" title="Export segmentation" onClick={() => void exportMasks()}><ArrowDownToLine size={16} /></button></div>
              {result.objects.length === 0 ? <div className="empty-results"><ScanLine size={20} /><p>No supported objects were found in this image.</p></div> : <div className="object-list">{result.objects.map(object => <ObjectRow key={object.id} object={object} active={activeId === object.id} hidden={hidden.includes(object.id)} onSelect={() => setActiveId(object.id)} onToggle={() => setHidden(current => current.includes(object.id) ? current.filter(id => id !== object.id) : [...current, object.id])} />)}</div>}
              {result.objects.length > 0 && <p className="confidence-note">Confidence is the model’s score for each label. It is not the chance the label is correct, and it is not the model’s overall accuracy. Detections below 25% are not shown.</p>}
              {activeObject && <div className="selected-card"><div className="eyebrow">SELECTED INSTANCE</div><div className="selected-title"><span className="object-swatch" style={{ backgroundColor: colorFor(activeObject.id) }} /><strong>{activeObject.label}</strong><span className="selected-score">{Math.round(activeObject.confidence * 100)}% confidence</span></div><dl className="selected-meta"><dt>Position</dt><dd>x {activeObject.bbox.x} · y {activeObject.bbox.y}</dd><dt>Size</dt><dd>{activeObject.bbox.width} × {activeObject.bbox.height} px</dd></dl><div className="selected-actions"><button className={`button ${mode === 'isolated' ? 'primary' : 'secondary'}`} onClick={() => setMode('isolated')}>Isolate object</button><button className={`button ${mode === 'cutout' ? 'primary' : 'secondary'}`} onClick={() => setMode('cutout')}>Remove background</button></div></div>}
              <div className="result-foot"><span>PRETRAINED MODEL</span><span>{result.model}</span></div>
            </>}
          </aside>
        </div>
      </>}
      <footer className="workspace-footer"><span>VisionLab <span className="footer-sep">/</span> Private image workspace</span><span>JPEG · PNG · WebP <span className="footer-sep">·</span> up to 10 MB</span></footer>
    </section>
    {cameraOpen && <CameraCapture onClose={() => setCameraOpen(false)} onCapture={chooseFile} />}
  </main>
}

function Landing({ onEnter }: { onEnter: () => void }) {
  const [status, setStatus] = useState<'checking' | 'ready' | 'offline'>('checking')
  useEffect(() => { const controller = new AbortController(); checkReady(controller.signal).then(() => setStatus('ready')).catch(() => setStatus('offline')); return () => controller.abort() }, [])
  return <main className="landing">
    <header className="landing-nav"><a className="wordmark" href="#"><span className="mark"><ScanLine size={18} strokeWidth={1.7} /></span>visionlab</a><span className="nav-note">A small studio for seeing clearly</span></header>
    <section className="hero">
      <div className="hero-copy"><div className="eyebrow hero-kicker"><span className="live-mark" /> COMPUTER VISION STUDIO <span className="hero-index">01 / 01</span></div><h1>See what’s<br /><em>inside</em> the image.</h1><p>Find the objects in a photograph, one instance at a time. Inspect their boundaries, then take the pixels you need.</p><button className="button primary enter-button" onClick={onEnter}>Enter VisionLab <ArrowRight size={16} /></button><div className="hero-caption"><span className={`status-dot ${status}`} />{status === 'ready' ? 'Model is ready' : status === 'checking' ? 'Checking model in background' : 'Model wakes when you begin'}</div></div>
      <div className="hero-art" aria-label="Abstract illustration of individual image masks"><div className="art-topline"><span>FIG. 01</span><span>INSTANCE STUDY</span></div><div className="art-grid"><div className="art-image"><div className="art-ground" /><div className="art-orb orb-one" /><div className="art-orb orb-two" /><div className="art-stem" /><div className="art-leaf" /><div className="art-box box-one"><span>01</span></div><div className="art-box box-two"><span>02</span></div><div className="art-cross cross-one">+</div><div className="art-cross cross-two">+</div><div className="art-coord">x 384<br />y 226</div></div><div className="art-side"><span className="art-label">SEGMENTS</span><div className="art-segment"><i className="seg-one" /><span>object 01</span><b>0.96</b></div><div className="art-segment"><i className="seg-two" /><span>object 02</span><b>0.91</b></div><div className="art-segment"><i className="seg-three" /><span>background</span><b>—</b></div><div className="art-scale"><span>00:01.42</span><span>640 × 480</span></div></div></div><div className="art-footer"><span>COCO · 80 CLASSES</span><span>LOCAL INFERENCE</span></div></div>
    </section><footer className="landing-footer"><span>PRETRAINED YOLO11 SEGMENTATION</span><span>Designed for careful image work <ArrowLeft size={12} /></span></footer>
  </main>
}

function UploadZone({ inputRef, drag, setDrag, onFile, onCamera, onSelect, error }: { inputRef: React.RefObject<HTMLInputElement>; drag: boolean; setDrag: (value: boolean) => void; onFile: (file: File) => void; onCamera: () => void; onSelect: () => void; error: string }) {
  return <div className="upload-page"><div className="upload-heading"><div className="eyebrow">YOUR WORKSPACE</div><h1>A clear view starts here.</h1><p>Bring an image to explore the objects inside it.</p></div><div className={`dropzone ${drag ? 'dragging' : ''}`} onDragOver={event => { event.preventDefault(); setDrag(true) }} onDragLeave={event => { if (!event.currentTarget.contains(event.relatedTarget as Node)) setDrag(false) }} onDrop={event => { event.preventDefault(); setDrag(false); const next = event.dataTransfer.files[0]; if (next) onFile(next) }}><div className="upload-icon"><ImagePlus size={22} strokeWidth={1.5} /></div><h2>Drop an image to begin</h2><p>or choose a file from your device</p><div className="upload-actions"><button className="button primary" onClick={onSelect}>Choose image</button><button className="button secondary" onClick={onCamera}><Camera size={15} /> Use camera</button></div><div className="format-note">JPEG, PNG or WebP <span>·</span> Maximum 10 MB</div><input ref={inputRef} className="sr-only" type="file" accept="image/jpeg,image/png,image/webp" onChange={event => { const next = event.target.files?.[0]; if (next) onFile(next) }} /></div>{error && <div className="upload-error"><CircleHelp size={15} />{error}</div>}<div className="privacy-note"><span className="privacy-dot" /><span>Images are processed in memory and discarded after your session.</span></div></div>
}

function ObjectRow({ object, active, hidden, onSelect, onToggle }: { object: DetectedObject; active: boolean; hidden: boolean; onSelect: () => void; onToggle: () => void }) {
  return <div className={`object-row ${active ? 'active' : ''} ${hidden ? 'is-hidden' : ''}`}><button className="object-select" onClick={onSelect}><span className="object-swatch" style={{ backgroundColor: colorFor(object.id) }} /><span className="object-info"><strong>{object.label}</strong><small>Instance {String(object.id + 1).padStart(2, '0')}</small></span><span className="object-confidence">{Math.round(object.confidence * 100)}<small>%</small></span></button><button className="visibility" title={hidden ? 'Show mask' : 'Hide mask'} onClick={onToggle}>{hidden ? <EyeOff size={15} /> : <Eye size={15} />}</button></div>
}

function MaskOverlay({ result, activeId, hidden }: { result: Segmentation; activeId: number | null; hidden: number[] }) {
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const layers = useMaskLayers(result)
  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas) return
    const { width, height } = overlaySize(result.image.width, result.image.height)
    canvas.width = width
    canvas.height = height
    if (!layers) return
    const context = canvas.getContext('2d')!
    for (const object of result.objects) {
      const layer = layers.get(object.id)
      if (!layer || hidden.includes(object.id)) continue
      context.globalAlpha = activeId === null || activeId === object.id ? 0.48 : 0.14
      context.drawImage(layer, 0, 0)
    }
  }, [result, layers, activeId, hidden])
  return <canvas ref={canvasRef} className="mask-canvas" />
}

function BoxOverlay({ result, activeId, hidden, onSelect, labeled = false }: { result: Segmentation; activeId: number | null; hidden: number[]; onSelect: (id: number) => void; labeled?: boolean }) {
  return <div className={`box-layer ${labeled ? 'labeled' : ''}`}>{result.objects.map(object => hidden.includes(object.id) ? null : <button key={object.id} className={`bbox ${activeId === object.id ? 'bbox-active' : ''}`} style={{ left: `${object.bbox.x / result.image.width * 100}%`, top: `${object.bbox.y / result.image.height * 100}%`, width: `${object.bbox.width / result.image.width * 100}%`, height: `${object.bbox.height / result.image.height * 100}%`, '--bbox-color': colorFor(object.id) } as React.CSSProperties} onClick={() => onSelect(object.id)}><span>{object.label} · {Math.round(object.confidence * 100)}%</span></button>)}</div>
}

function CameraCapture({ onClose, onCapture }: { onClose: () => void; onCapture: (file: File) => void }) {
  const video = useRef<HTMLVideoElement>(null)
  const stream = useRef<MediaStream | null>(null)
  const [cameraError, setCameraError] = useState('')
  useEffect(() => {
    let alive = true
    navigator.mediaDevices?.getUserMedia({ video: { facingMode: 'environment' }, audio: false }).then(media => { if (alive && video.current) { stream.current = media; video.current.srcObject = media } else media.getTracks().forEach(track => track.stop()) }).catch(() => setCameraError('Camera access is unavailable. Check browser permissions or choose an image instead.'))
    return () => { alive = false; stream.current?.getTracks().forEach(track => track.stop()) }
  }, [])
  const capture = async () => {
    if (!video.current || !video.current.videoWidth) return
    const canvas = document.createElement('canvas')
    canvas.width = video.current.videoWidth
    canvas.height = video.current.videoHeight
    canvas.getContext('2d')!.drawImage(video.current, 0, 0)
    const blob = await new Promise<Blob | null>(resolve => canvas.toBlob(resolve, 'image/jpeg', 0.92))
    if (blob) { onCapture(new File([blob], 'camera-capture.jpg', { type: 'image/jpeg' })); onClose() }
  }
  return <div className="modal-backdrop" onMouseDown={event => { if (event.target === event.currentTarget) onClose() }}><section className="camera-modal"><header><strong>Capture an image</strong><button className="icon-button" onClick={onClose}><X size={17} /></button></header>{cameraError ? <p className="camera-error">{cameraError}</p> : <video ref={video} autoPlay playsInline muted />}{!cameraError && <button className="button primary full" onClick={() => void capture()}>Capture still</button>}</section></div>
}

function loadImage(src: string) { return new Promise<HTMLImageElement>((resolve, reject) => { const image = new Image(); image.onload = () => resolve(image); image.onerror = () => reject(new Error('Image data could not be decoded.')); image.src = src }) }

function createCanvas(width: number, height: number) {
  const canvas = document.createElement('canvas')
  canvas.width = width
  canvas.height = height
  return canvas
}

function overlaySize(width: number, height: number) {
  const scale = Math.min(1, overlayEdge / Math.max(width, height))
  return { width: Math.max(1, Math.round(width * scale)), height: Math.max(1, Math.round(height * scale)) }
}

async function loadMask(encoded: string, width: number, height: number) {
  const image = await loadImage(`data:image/png;base64,${encoded}`)
  const canvas = createCanvas(width, height)
  const context = canvas.getContext('2d')!
  context.drawImage(image, 0, 0, width, height)
  const probe = createCanvas(16, 16).getContext('2d')!
  probe.drawImage(image, 0, 0, 16, 16)
  const opaque = probe.getImageData(0, 0, 16, 16).data.every((value, index) => index % 4 !== 3 || value === 255)
  if (opaque) {
    const pixels = context.getImageData(0, 0, width, height)
    for (let index = 0; index < pixels.data.length; index += 4) pixels.data[index + 3] = pixels.data[index]
    context.putImageData(pixels, 0, 0)
  }
  return canvas
}

async function maskLayer(object: DetectedObject, width: number, height: number) {
  const canvas = await loadMask(object.mask, width, height)
  const context = canvas.getContext('2d')!
  context.globalCompositeOperation = 'source-in'
  context.fillStyle = colorFor(object.id)
  context.fillRect(0, 0, width, height)
  return canvas
}

function canvasToBlob(canvas: HTMLCanvasElement) {
  return new Promise<Blob>((resolve, reject) => canvas.toBlob(blob => blob ? resolve(blob) : reject(new Error('The image could not be exported.')), 'image/png'))
}

function saveBlob(blob: Blob, name: string) {
  const url = URL.createObjectURL(blob)
  const link = document.createElement('a')
  link.href = url
  link.download = name
  document.body.appendChild(link)
  link.click()
  link.remove()
  window.setTimeout(() => URL.revokeObjectURL(url), 10_000)
}

async function buildMaskExport(source: string, result: Segmentation, hidden: number[]) {
  const { width, height } = result.image
  const canvas = createCanvas(width, height)
  const context = canvas.getContext('2d')!
  context.drawImage(await loadImage(source), 0, 0, width, height)
  context.globalAlpha = 0.52
  for (const object of result.objects) {
    if (hidden.includes(object.id)) continue
    context.drawImage(await maskLayer(object, width, height), 0, 0)
  }
  return canvasToBlob(canvas)
}

async function buildCutout(source: string, result: Segmentation, ids: number[], crop: boolean) {
  const { width, height } = result.image
  const objects = result.objects.filter(object => ids.includes(object.id))
  const canvas = createCanvas(width, height)
  const context = canvas.getContext('2d')!
  for (const object of objects) context.drawImage(await loadMask(object.mask, width, height), 0, 0)
  context.globalCompositeOperation = 'source-in'
  context.drawImage(await loadImage(source), 0, 0, width, height)
  let output = canvas
  if (crop && objects.length === 1) {
    const x = Math.min(Math.max(Math.floor(objects[0].bbox.x), 0), width - 1)
    const y = Math.min(Math.max(Math.floor(objects[0].bbox.y), 0), height - 1)
    const boxWidth = Math.min(Math.max(Math.ceil(objects[0].bbox.width), 1), width - x)
    const boxHeight = Math.min(Math.max(Math.ceil(objects[0].bbox.height), 1), height - y)
    output = createCanvas(boxWidth, boxHeight)
    output.getContext('2d')!.drawImage(canvas, x, y, boxWidth, boxHeight, 0, 0, boxWidth, boxHeight)
  }
  const blob = await canvasToBlob(output)
  return { url: URL.createObjectURL(blob), width: output.width, height: output.height }
}

type Cutout = { key: string; url: string; width: number; height: number }

function useMaskLayers(result: Segmentation) {
  const [built, setBuilt] = useState<{ result: Segmentation; layers: Map<number, HTMLCanvasElement> } | null>(null)
  useEffect(() => {
    let cancelled = false
    const { width, height } = overlaySize(result.image.width, result.image.height)
    const build = async () => {
      const layers = new Map<number, HTMLCanvasElement>()
      for (const object of result.objects) {
        layers.set(object.id, await maskLayer(object, width, height))
        if (cancelled) return
      }
      setBuilt({ result, layers })
    }
    build().catch(() => undefined)
    return () => { cancelled = true }
  }, [result])
  return built?.result === result ? built.layers : null
}

function useCutout(source: string, result: Segmentation | null, ids: number[], crop: boolean) {
  const [output, setOutput] = useState<Cutout | null>(null)
  const [failed, setFailed] = useState('')
  const key = `${source}|${crop}|${ids.join(',')}`
  const active = Boolean(result) && ids.length > 0 && Boolean(source)
  useEffect(() => {
    if (!result || !active) return
    let cancelled = false
    let created = ''
    buildCutout(source, result, ids, crop).then(next => {
      if (cancelled) { URL.revokeObjectURL(next.url); return }
      created = next.url
      setFailed('')
      setOutput({ key, ...next })
    }).catch(() => { if (!cancelled) setFailed(key) })
    return () => {
      cancelled = true
      if (created) { URL.revokeObjectURL(created); setOutput(current => current?.url === created ? null : current) }
    }
  }, [result, key, active])
  const ready = output?.key === key ? output : null
  const status = !active ? 'empty' : ready ? 'ready' : failed === key ? 'failed' : 'loading'
  return { output: ready, status }
}

export default App
