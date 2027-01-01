import { useState } from 'react'

type Prediction = { label: string; probability: number }

export default function App() {
  const [file, setFile] = useState<File | null>(null)
  const [preview, setPreview] = useState('')
  const [model, setModel] = useState('resnet18')
  const [results, setResults] = useState<Prediction[]>([])
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')

  function chooseFile(f: File | null) {
    if (preview) URL.revokeObjectURL(preview)
    setFile(f)
    setPreview(f ? URL.createObjectURL(f) : '')
    setResults([])
    setError('')
  }

  async function predict() {
    if (!file) return
    setLoading(true)
    setError('')
    const body = new FormData()
    body.append('file', file)
    try {
      const res = await fetch(`/api/predict?model=${model}`, { method: 'POST', body })
      if (!res.ok) throw new Error(`Request failed (${res.status})`)
      const data: { predictions: Prediction[] } = await res.json()
      setResults(data.predictions)
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Something went wrong')
    } finally {
      setLoading(false)
    }
  }

  return (
    <main className="mx-auto max-w-md space-y-4 p-6">
      <h1 className="text-2xl font-bold">CIFAR-10 Classifier</h1>

      <select value={model} disabled={loading}
        onChange={(e) => { setModel(e.target.value); setResults([]) }}
        className="w-full rounded border p-2">
        <option value="resnet18">ResNet-18 (pretrained)</option>
        <option value="custom_cnn">Custom CNN</option>
      </select>

      <input type="file" accept="image/*" disabled={loading}
        onChange={(e) => chooseFile(e.target.files?.[0] ?? null)}
        className="w-full rounded border p-2" />

      {preview && <img src={preview} alt="Selected" className="mx-auto max-h-64 rounded" />}

      <button onClick={predict} disabled={!file || loading}
        className="w-full rounded bg-blue-600 p-2 text-white disabled:opacity-50">
        {loading ? 'Predicting…' : 'Predict'}
      </button>

      {error && <p className="text-red-600">{error}</p>}

      {results.map((r) => (
        <div key={r.label}>
          <div className="flex justify-between">
            <span>{r.label}</span>
            <span>{(r.probability * 100).toFixed(1)}%</span>
          </div>
          <div className="h-2 rounded bg-gray-200">
            <div className="h-2 rounded bg-blue-600" style={{ width: `${r.probability * 100}%` }} />
          </div>
        </div>
      ))}
    </main>
  )
}