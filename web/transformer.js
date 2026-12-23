// The same transformer as transformer.py, written in plain JavaScript.
// It only predicts (no training), one token at a time, using the KV cache.
//
//   for each layer:  x = x + Attention(norm(x));  x = x + MLP(norm(x))
//   then:            logits = W_out · norm(x)

// out = W x, where W has out.length rows. Eight products per loop turn keeps it fast.
function matVec(W, x, out) {
  const cols = x.length;
  for (let row = 0, k = 0; row < out.length; row++) {
    let a = 0, b = 0, c = 0, d = 0;
    for (let j = 0; j < cols; j += 8, k += 8) {
      a += W[k] * x[j] + W[k + 4] * x[j + 4];
      b += W[k + 1] * x[j + 1] + W[k + 5] * x[j + 5];
      c += W[k + 2] * x[j + 2] + W[k + 6] * x[j + 6];
      d += W[k + 3] * x[j + 3] + W[k + 7] * x[j + 7];
    }
    out[row] = a + b + c + d;
  }
}

function rmsNorm(x, out) {
  let sum = 0;
  for (let i = 0; i < x.length; i++) sum += x[i] * x[i];
  const scale = 1 / Math.sqrt(sum / x.length + 1e-5);
  for (let i = 0; i < x.length; i++) out[i] = x[i] * scale;
}

export class Transformer {
  // info: the contents of model.json.  weights: a Float32Array of weights.bin.
  constructor(info, weights) {
    const { dim, n_heads, max_seq_len, ffn_dim, num_layers } = info.config;
    if (dim % 8) throw new Error("matVec needs dim to be a multiple of 8");
    Object.assign(this, { dim, heads: n_heads, maxLen: max_seq_len, vocab: info.vocab });
    const get = (name) => {
      const t = info.tensors.find((x) => x.name === name);
      return weights.subarray(t.offset, t.offset + t.shape[0] * t.shape[1]);
    };
    this.embedding = get("embedding.weight");
    this.position = get("pos_embeddings");
    this.output = get("output.weight");
    this.layers = Array.from({ length: num_layers }, (_, i) => ({
      wq: get(`layers.${i}.attn.wq.weight`), wk: get(`layers.${i}.attn.wk.weight`),
      wv: get(`layers.${i}.attn.wv.weight`), wp: get(`layers.${i}.attn.wp.weight`),
      w1: get(`layers.${i}.mlp.w1.weight`), w2: get(`layers.${i}.mlp.w2.weight`),
      keys: new Float32Array(max_seq_len * dim), values: new Float32Array(max_seq_len * dim),
    }));
    // Scratch space, reused on every step
    this.x = new Float32Array(dim);
    this.n = new Float32Array(dim);
    this.q = new Float32Array(dim);
    this.y = new Float32Array(dim);
    this.d = new Float32Array(dim);
    this.h = new Float32Array(ffn_dim);
    this.scores = new Float32Array(max_seq_len);
    this.logits = new Float32Array(info.vocab.length);
  }

  // Read one token at position pos. Keys and values of positions 0..pos-1 must already
  // be in the cache. Returns the scores for the next token (overwritten by the next call).
  step(token, pos, wantLogits = true) {
    const { dim, heads, x, n, q, y, d, h, scores } = this;
    const size = dim / heads, root = Math.sqrt(size);
    for (let i = 0; i < dim; i++) x[i] = this.embedding[token * dim + i] + this.position[pos * dim + i];

    for (const L of this.layers) {
      rmsNorm(x, n);
      matVec(L.wq, n, q);
      matVec(L.wk, n, L.keys.subarray(pos * dim, (pos + 1) * dim));
      matVec(L.wv, n, L.values.subarray(pos * dim, (pos + 1) * dim));
      y.fill(0);
      for (let head = 0; head < heads; head++) {
        const from = head * size;
        let best = -Infinity, total = 0;
        for (let t = 0; t <= pos; t++) {                        // how relevant is each earlier shot?
          let s = 0;
          for (let i = from; i < from + size; i++) s += q[i] * L.keys[t * dim + i];
          scores[t] = s / root;
          if (scores[t] > best) best = scores[t];
        }
        for (let t = 0; t <= pos; t++) total += scores[t] = Math.exp(scores[t] - best);
        for (let t = 0; t <= pos; t++) {                        // weighted mix of what they offer
          const w = scores[t] / total;
          for (let i = from; i < from + size; i++) y[i] += w * L.values[t * dim + i];
        }
      }
      matVec(L.wp, y, d);
      for (let i = 0; i < dim; i++) x[i] += d[i];

      rmsNorm(x, n);
      matVec(L.w1, n, h);
      for (let i = 0; i < h.length; i++) h[i] = h[i] / (1 + Math.exp(-h[i]));      // silu
      matVec(L.w2, h, d);
      for (let i = 0; i < dim; i++) x[i] += d[i];
    }
    if (!wantLogits) return null;
    rmsNorm(x, n);
    matVec(this.output, n, this.logits);                        // skips the unused padding rows
    return this.logits;
  }

  // Read a whole list of token ids from the start; returns the scores after the last one.
  read(ids) {
    let logits = null;
    ids.forEach((id, pos) => { logits = this.step(id, pos, pos === ids.length - 1); });
    return logits;
  }
}
