//! Hand-written wgpu MLP trainer: tiled vec4 matmul, GELU, softmax-CE, AdamW, all forward/backward kernels.
//! Usage: gputrain <mode> <hidden> <hidden_layers> <epochs> [batch=4096] [lr=2e-3]      (trains, evaluates)
//!        gputrain gradcheck                                                              (GPU vs f64 CPU reference)
use std::io::Read;
use wgpu::util::DeviceExt;

const MATMUL: &str = r#"
@group(0) @binding(0) var<storage, read> a: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> b: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> c: array<vec4<f32>>;
struct P { m: u32, n: u32, k: u32, pad: u32 };
@group(0) @binding(3) var<uniform> p: P;
var<workgroup> ta: array<f32, 1024>;
var<workgroup> tb: array<vec4<f32>, 256>;
@compute @workgroup_size(16,16)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) l: vec3<u32>) {
  let n4 = p.n / 4u; let k4 = p.k / 4u;
  let t = l.y*16u + l.x;
  var acc: array<vec4<f32>, 4>;
  for (var i = 0u; i < 4u; i++) { acc[i] = vec4<f32>(0.0); }
  let arow = wg.y*64u + t/4u; let acol4 = t%4u;
  let bk = t/16u; let bcol4 = wg.x*16u + t%16u;
  for (var k0 = 0u; k0 < p.k; k0 += 16u) {
    let av = a[arow*k4 + k0/4u + acol4];
    let m = t/4u; let kk = (t%4u)*4u;
    ta[(kk+0u)*64u+m] = av.x; ta[(kk+1u)*64u+m] = av.y; ta[(kk+2u)*64u+m] = av.z; ta[(kk+3u)*64u+m] = av.w;
    tb[t] = b[(k0+bk)*n4 + bcol4];
    workgroupBarrier();
    for (var k = 0u; k < 16u; k++) {
      let am = vec4<f32>(ta[k*64u+l.y*4u], ta[k*64u+l.y*4u+1u], ta[k*64u+l.y*4u+2u], ta[k*64u+l.y*4u+3u]);
      let bv = tb[k*16u + l.x];
      acc[0] += am.x * bv; acc[1] += am.y * bv; acc[2] += am.z * bv; acc[3] += am.w * bv;
    }
    workgroupBarrier();
  }
  for (var i = 0u; i < 4u; i++) { c[(wg.y*64u + l.y*4u + i)*n4 + wg.x*16u + l.x] = acc[i]; }
}
"#;

const TRANSPOSE: &str = r#"
@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;
struct P { r: u32, c: u32, a: u32, b: u32 };
@group(0) @binding(2) var<uniform> p: P;
var<workgroup> tile: array<f32, 272>; // 16 x 17
@compute @workgroup_size(16,16)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) l: vec3<u32>) {
  let r = wg.y*16u + l.y; let c = wg.x*16u + l.x;
  tile[l.y*17u + l.x] = src[r*p.c + c];
  workgroupBarrier();
  let orow = wg.x*16u + l.y; let ocol = wg.y*16u + l.x;
  dst[orow*p.r + ocol] = tile[l.x*17u + l.y];
}
"#;

const GELU_FN: &str = r#"
fn gelu(z: f32) -> f32 { let u = 0.7978845608 * (z + 0.044715*z*z*z); return 0.5*z*(1.0 + tanh(clamp(u,-15.0,15.0))); }
fn gelu_d(z: f32) -> f32 {
  let u = 0.7978845608 * (z + 0.044715*z*z*z); let th = tanh(clamp(u,-15.0,15.0));
  return 0.5*(1.0+th) + 0.5*z*(1.0-th*th)*0.7978845608*(1.0 + 3.0*0.044715*z*z);
}
"#;

const BIAS_ACT: &str = r#"
@group(0) @binding(0) var<storage, read_write> zz: array<f32>;
@group(0) @binding(1) var<storage, read> bias: array<f32>;
@group(0) @binding(2) var<storage, read_write> aa: array<f32>;
struct P { total: u32, ncols: u32, act: u32, pad: u32 };
@group(0) @binding(3) var<uniform> p: P;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let i = g.x; if (i >= p.total) { return; }
  let z = zz[i] + bias[i % p.ncols]; zz[i] = z;
  if (p.act == 1u) { aa[i] = gelu(z); } else { aa[i] = z; }
}
"#;

const GELU_BWD: &str = r#"
@group(0) @binding(0) var<storage, read> da: array<f32>;
@group(0) @binding(1) var<storage, read> zz: array<f32>;
@group(0) @binding(2) var<storage, read_write> dz: array<f32>;
struct P { total: u32, a: u32, b: u32, c: u32 };
@group(0) @binding(3) var<uniform> p: P;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let i = g.x; if (i >= p.total) { return; }
  dz[i] = da[i] * gelu_d(zz[i]);
}
"#;

const COLSUM: &str = r#"
@group(0) @binding(0) var<storage, read> dz: array<f32>;
@group(0) @binding(1) var<storage, read_write> db: array<f32>;
struct P { rows: u32, cols: u32, a: u32, b: u32 };
@group(0) @binding(2) var<uniform> p: P;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let c = g.x; if (c >= p.cols) { return; }
  var s = 0.0;
  for (var r = 0u; r < p.rows; r++) { s += dz[r*p.cols + c]; }
  db[c] = s;
}
"#;

const CE: &str = r#"
@group(0) @binding(0) var<storage, read> logits: array<f32>;
@group(0) @binding(1) var<storage, read> labels: array<u32>;
@group(0) @binding(2) var<storage, read_write> dz: array<f32>;
@group(0) @binding(3) var<storage, read_write> rowout: array<f32>; // [2*row]=loss(nats), [2*row+1]=correct
struct P { rows: u32, v: u32, train: u32, pad: u32 };
@group(0) @binding(4) var<uniform> p: P;
var<workgroup> red: array<f32, 128>;
var<workgroup> redu: array<u32, 128>;
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) l: vec3<u32>) {
  let row = wg.x; let base = row * p.v; let t = l.x;
  var mx = -3.0e38;
  for (var j = t; j < p.v; j += 128u) { mx = max(mx, logits[base + j]); }
  red[t] = mx; workgroupBarrier();
  for (var s = 64u; s > 0u; s >>= 1u) { if (t < s) { red[t] = max(red[t], red[t+s]); } workgroupBarrier(); }
  let m = red[0]; workgroupBarrier();
  var sm = 0.0;
  for (var j = t; j < p.v; j += 128u) { sm += exp(logits[base + j] - m); }
  red[t] = sm; workgroupBarrier();
  for (var s = 64u; s > 0u; s >>= 1u) { if (t < s) { red[t] += red[t+s]; } workgroupBarrier(); }
  let tot = red[0]; let lse = m + log(tot);
  let lab = labels[row];
  if (p.train == 1u) {
    for (var j = t; j < p.v; j += 128u) {
      var pj = exp(logits[base + j] - lse); if (j == lab) { pj -= 1.0; }
      dz[base + j] = pj / f32(p.rows);
    }
  }
  var am = 0xffffffffu;
  for (var j = t; j < p.v; j += 128u) { if (logits[base + j] >= m) { am = min(am, j); } }
  redu[t] = am; workgroupBarrier();
  for (var s = 64u; s > 0u; s >>= 1u) { if (t < s) { redu[t] = min(redu[t], redu[t+s]); } workgroupBarrier(); }
  if (t == 0u) { rowout[3u*row+2u] = bitcast<f32>(redu[0]); }
  if (t == 0u) { let ll = logits[base + lab]; rowout[3u*row] = lse - ll; rowout[3u*row+1u] = select(0.0, 1.0, ll >= m); }
}
"#;

const MSE: &str = r#"
@group(0) @binding(0) var<storage, read> pred: array<f32>;
@group(0) @binding(1) var<storage, read> tgt: array<f32>;
@group(0) @binding(2) var<storage, read_write> dz: array<f32>;
@group(0) @binding(3) var<storage, read_write> rowout: array<f32>;
struct P { rows: u32, v: u32, train: u32, k: u32 };
@group(0) @binding(4) var<uniform> p: P;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let row = g.x; if (row >= p.rows) { return; }
  var s = 0.0;
  for (var j = 0u; j < p.k; j++) {
    let d = pred[row*p.v + j] - tgt[row*p.v + j]; s += d*d;
    if (p.train == 1u) { dz[row*p.v + j] = 2.0*clamp(d, -3.0, 3.0)/(f32(p.rows)*f32(p.k)); }
  }
  rowout[3u*row] = s; rowout[3u*row+1u] = 0.0; rowout[3u*row+2u] = 0.0;
}
"#;

const ADAM: &str = r#"
@group(0) @binding(0) var<storage, read_write> w: array<f32>;
@group(0) @binding(1) var<storage, read> g: array<f32>;
@group(0) @binding(2) var<storage, read_write> m: array<f32>;
@group(0) @binding(3) var<storage, read_write> v: array<f32>;
struct P { lr: f32, b1: f32, b2: f32, eps: f32, wd: f32, bc1: f32, bc2: f32, n: u32 };
@group(0) @binding(4) var<uniform> p: P;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gi: vec3<u32>) {
  let i = gi.x; if (i >= arrayLength(&w)) { return; }
  let gr = g[i]; let mi = p.b1*m[i] + (1.0-p.b1)*gr; let vi = p.b2*v[i] + (1.0-p.b2)*gr*gr;
  m[i] = mi; v[i] = vi;
  w[i] = w[i]*(1.0 - p.lr*p.wd) - p.lr * (mi/p.bc1) / (sqrt(vi/p.bc2) + p.eps);
}
"#;

struct Gpu { dev: wgpu::Device, q: wgpu::Queue }
struct Op { pl: wgpu::ComputePipeline, bg: wgpu::BindGroup, dims: (u32, u32, u32) }

impl Gpu {
    fn new() -> Gpu {
        let inst = wgpu::Instance::default();
        let ad = pollster::block_on(inst.request_adapter(&wgpu::RequestAdapterOptions::default())).expect("no adapter");
        eprintln!("adapter: {}", ad.get_info().name);
        let lim = ad.limits();
        let (dev, q) = pollster::block_on(ad.request_device(&wgpu::DeviceDescriptor {
            required_limits: wgpu::Limits { max_storage_buffer_binding_size: lim.max_storage_buffer_binding_size, max_buffer_size: lim.max_buffer_size, ..Default::default() },
            ..Default::default() }, None)).unwrap();
        Gpu { dev, q }
    }
    fn buf(&self, n: usize) -> wgpu::Buffer {
        self.dev.create_buffer(&wgpu::BufferDescriptor { label: None, size: (n * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false })
    }
    fn buf_init(&self, d: &[f32]) -> wgpu::Buffer {
        self.dev.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: bytemuck::cast_slice(d),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST })
    }
    fn uni(&self, d: &[u32; 4]) -> wgpu::Buffer {
        self.dev.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: bytemuck::cast_slice(d), usage: wgpu::BufferUsages::UNIFORM })
    }
    fn pipeline(&self, src: &str) -> wgpu::ComputePipeline {
        let sm = self.dev.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl(src.into()) });
        self.dev.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: None, layout: None, module: &sm, entry_point: Some("main"),
            compilation_options: Default::default(), cache: None })
    }
    fn op(&self, pl: &wgpu::ComputePipeline, binds: &[wgpu::BindingResource], dims: (u32, u32, u32)) -> Op {
        let entries: Vec<_> = binds.iter().enumerate().map(|(i, r)| wgpu::BindGroupEntry { binding: i as u32, resource: r.clone() }).collect();
        let bg = self.dev.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &pl.get_bind_group_layout(0), entries: &entries });
        Op { pl: pl.clone(), bg, dims }
    }
    fn read(&self, b: &wgpu::Buffer, n: usize) -> Vec<f32> {
        let rb = self.dev.create_buffer(&wgpu::BufferDescriptor { label: None, size: (n * 4) as u64, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let mut e = self.dev.create_command_encoder(&Default::default());
        e.copy_buffer_to_buffer(b, 0, &rb, 0, (n * 4) as u64);
        self.q.submit([e.finish()]);
        let sl = rb.slice(..); sl.map_async(wgpu::MapMode::Read, |_| {}); self.dev.poll(wgpu::Maintain::Wait);
        let v: Vec<f32> = bytemuck::cast_slice(&sl.get_mapped_range()).to_vec(); v
    }
    fn run(&self, ops: &[&Op]) {
        let mut e = self.dev.create_command_encoder(&Default::default());
        { let mut p = e.begin_compute_pass(&Default::default());
          for o in ops { p.set_pipeline(&o.pl); p.set_bind_group(0, &o.bg, &[]); p.dispatch_workgroups(o.dims.0, o.dims.1, o.dims.2); } }
        self.q.submit([e.finish()]);
    }
}

struct Pipes { mm: wgpu::ComputePipeline, tr: wgpu::ComputePipeline, ba: wgpu::ComputePipeline, gb: wgpu::ComputePipeline,
               cs: wgpu::ComputePipeline, ce: wgpu::ComputePipeline, ad: wgpu::ComputePipeline, ms: wgpu::ComputePipeline }

struct Net {
    sizes: Vec<usize>, // layer widths: [Fp, H, ..., H, V]
    bsz: usize,
    x: wgpu::Buffer, labels: wgpu::Buffer, rowout: wgpu::Buffer,
    w: Vec<wgpu::Buffer>, b: Vec<wgpu::Buffer>,
    fwd: Vec<Op>, ce_eval: Op, ce_train: Op, mse_eval: Op, mse_train: Op, tgt: wgpu::Buffer, reg_k: u32, bwd: Vec<Op>, adam: Vec<Op>,
    adam_u: [wgpu::Buffer; 2],
    dw: Vec<wgpu::Buffer>, db: Vec<wgpu::Buffer>,
    mom: Vec<wgpu::Buffer>, // [mw.., vw.., mb.., vb..] Adam moments, for checkpointing
    #[allow(dead_code)] keep: Vec<wgpu::Buffer>,
}

fn build(g: &Gpu, sizes: &[usize], bsz: usize, winit: &[Vec<f32>], reg_k: u32) -> Net {
    let pp = Pipes {
        mm: g.pipeline(MATMUL), tr: g.pipeline(TRANSPOSE),
        ba: g.pipeline(&format!("{GELU_FN}{BIAS_ACT}")), gb: g.pipeline(&format!("{GELU_FN}{GELU_BWD}")),
        cs: g.pipeline(COLSUM), ce: g.pipeline(CE), ad: g.pipeline(ADAM), ms: g.pipeline(MSE) };
    let nl = sizes.len() - 1;
    let (b, v) = (bsz, *sizes.last().unwrap());
    let x = g.buf(b * sizes[0]); let labels = g.buf(b); let rowout = g.buf(3 * b);
    let mut keep: Vec<wgpu::Buffer> = vec![];
    let mut w = vec![]; let mut bias = vec![]; let mut dw = vec![]; let mut db = vec![];
    let (mut mw, mut vw, mut mb, mut vb) = (vec![], vec![], vec![], vec![]);
    for l in 0..nl {
        let (i, o) = (sizes[l], sizes[l + 1]);
        w.push(g.buf_init(&winit[l])); bias.push(g.buf_init(&vec![0.0; o]));
        dw.push(g.buf(i * o)); db.push(g.buf(o));
        mw.push(g.buf_init(&vec![0.0; i * o])); vw.push(g.buf_init(&vec![0.0; i * o]));
        mb.push(g.buf_init(&vec![0.0; o])); vb.push(g.buf_init(&vec![0.0; o]));
    }
    // activations: z[l] = preact of layer l (b x out), a[l] = post-act; a_in[l] = input to layer l
    let z: Vec<_> = (0..nl).map(|l| g.buf(b * sizes[l + 1])).collect();
    let a: Vec<_> = (0..nl).map(|l| g.buf(b * sizes[l + 1])).collect();
    let dz: Vec<_> = (0..nl).map(|l| g.buf(b * sizes[l + 1])).collect();
    let da: Vec<_> = (0..nl).map(|l| g.buf(b * sizes[l + 1])).collect(); // da[l] = grad wrt a[l]
    let xt = g.buf(b * sizes[0]);
    let at: Vec<_> = (0..nl).map(|l| g.buf(b * sizes[l + 1])).collect();
    let wt: Vec<_> = (0..nl).map(|l| g.buf(sizes[l] * sizes[l + 1])).collect();
    let inp = |l: usize| if l == 0 { &x } else { &a[l - 1] };
    let inpt = |l: usize| if l == 0 { &xt } else { &at[l - 1] };
    let mut fwd = vec![]; let mut bwd = vec![];
    let mm = |g: &Gpu, a_: &wgpu::Buffer, b_: &wgpu::Buffer, c_: &wgpu::Buffer, m: usize, n: usize, k: usize, keep: &mut Vec<wgpu::Buffer>| {
        assert!(m % 64 == 0 && n % 64 == 0 && k % 16 == 0, "dims {m}x{n}x{k}");
        let u = g.uni(&[m as u32, n as u32, k as u32, 0]);
        let o = g.op(&pp.mm, &[a_.as_entire_binding(), b_.as_entire_binding(), c_.as_entire_binding(), u.as_entire_binding()], ((n / 64) as u32, (m / 64) as u32, 1));
        keep.push(u); o };
    let tr = |g: &Gpu, s: &wgpu::Buffer, d: &wgpu::Buffer, r: usize, c: usize, keep: &mut Vec<wgpu::Buffer>| {
        let u = g.uni(&[r as u32, c as u32, 0, 0]);
        let o = g.op(&pp.tr, &[s.as_entire_binding(), d.as_entire_binding(), u.as_entire_binding()], ((c / 16) as u32, (r / 16) as u32, 1));
        keep.push(u); o };
    for l in 0..nl {
        let (i, o) = (sizes[l], sizes[l + 1]);
        fwd.push(mm(g, inp(l), &w[l], &z[l], b, o, i, &mut keep));
        let u = g.uni(&[(b * o) as u32, o as u32, if l + 1 < nl { 1 } else { 0 }, 0]);
        fwd.push(g.op(&pp.ba, &[z[l].as_entire_binding(), bias[l].as_entire_binding(), a[l].as_entire_binding(), u.as_entire_binding()], (((b * o + 255) / 256) as u32, 1, 1)));
        keep.push(u);
    }
    // backward
    let ucs = |rows: usize, cols: usize, g: &Gpu| g.uni(&[rows as u32, cols as u32, 0, 0]);
    let uce_e = g.uni(&[b as u32, v as u32, 0, 0]); let uce_t = g.uni(&[b as u32, v as u32, 1, 0]);
    let ce_eval = g.op(&pp.ce, &[z[nl - 1].as_entire_binding(), labels.as_entire_binding(), dz[nl - 1].as_entire_binding(), rowout.as_entire_binding(), uce_e.as_entire_binding()], (b as u32, 1, 1));
    let ce_train = g.op(&pp.ce, &[z[nl - 1].as_entire_binding(), labels.as_entire_binding(), dz[nl - 1].as_entire_binding(), rowout.as_entire_binding(), uce_t.as_entire_binding()], (b as u32, 1, 1));
    keep.push(uce_e); keep.push(uce_t);
    let tgt = g.buf(b * v);
    let ume = g.uni(&[b as u32, v as u32, 0, reg_k]); let umt = g.uni(&[b as u32, v as u32, 1, reg_k]);
    let mse_eval = g.op(&pp.ms, &[z[nl - 1].as_entire_binding(), tgt.as_entire_binding(), dz[nl - 1].as_entire_binding(), rowout.as_entire_binding(), ume.as_entire_binding()], (((b + 63) / 64) as u32, 1, 1));
    let mse_train = g.op(&pp.ms, &[z[nl - 1].as_entire_binding(), tgt.as_entire_binding(), dz[nl - 1].as_entire_binding(), rowout.as_entire_binding(), umt.as_entire_binding()], (((b + 63) / 64) as u32, 1, 1));
    keep.push(ume); keep.push(umt);
    for l in (0..nl).rev() {
        let (i, o) = (sizes[l], sizes[l + 1]);
        // dW = in^T (i x b) . dz (b x o); db = colsum(dz)
        bwd.push(tr(g, inp(l), inpt(l), b, i, &mut keep));
        bwd.push(mm(g, inpt(l), &dz[l], &dw[l], i, o, b, &mut keep));
        let u = ucs(b, o, g);
        bwd.push(g.op(&pp.cs, &[dz[l].as_entire_binding(), db[l].as_entire_binding(), u.as_entire_binding()], (((o + 63) / 64) as u32, 1, 1)));
        keep.push(u);
        if l > 0 {
            // da[l-1] = dz[l] (b x o) . W^T (o x i)
            bwd.push(tr(g, &w[l], &wt[l], i, o, &mut keep));
            bwd.push(mm(g, &dz[l], &wt[l], &da[l - 1], b, i, o, &mut keep));
            let u = g.uni(&[(b * i) as u32, 0, 0, 0]);
            bwd.push(g.op(&pp.gb, &[da[l - 1].as_entire_binding(), z[l - 1].as_entire_binding(), dz[l - 1].as_entire_binding(), u.as_entire_binding()], (((b * i + 255) / 256) as u32, 1, 1)));
            keep.push(u);
        }
    }
    // adam: uniform[0] with weight decay (weights), uniform[1] without (biases)
    let mk_adam_u = || g.dev.create_buffer(&wgpu::BufferDescriptor { label: None, size: 32, usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
    let adam_u = [mk_adam_u(), mk_adam_u()];
    let mut adam = vec![];
    for l in 0..nl {
        let (i, o) = (sizes[l], sizes[l + 1]);
        adam.push(g.op(&pp.ad, &[w[l].as_entire_binding(), dw[l].as_entire_binding(), mw[l].as_entire_binding(), vw[l].as_entire_binding(), adam_u[0].as_entire_binding()], (((i * o + 255) / 256) as u32, 1, 1)));
        adam.push(g.op(&pp.ad, &[bias[l].as_entire_binding(), db[l].as_entire_binding(), mb[l].as_entire_binding(), vb[l].as_entire_binding(), adam_u[1].as_entire_binding()], (((o + 255) / 256) as u32, 1, 1)));
    }
    let mom: Vec<wgpu::Buffer> = mw.iter().chain(vw.iter()).chain(mb.iter()).chain(vb.iter()).cloned().collect();
    for v_ in [z, a, dz, da, at, wt, mw, vw, mb, vb] { keep.extend(v_); }
    keep.push(xt);
    Net { sizes: sizes.to_vec(), bsz, x, labels, rowout, w, b: bias, fwd, ce_eval, ce_train, mse_eval, mse_train, tgt, reg_k, bwd, adam, adam_u, dw, db, mom, keep }
}

fn all_state(net: &Net) -> Vec<(&wgpu::Buffer, usize)> {
    let nl = net.sizes.len() - 1; let mut v = vec![];
    for l in 0..nl { v.push((&net.w[l], net.sizes[l] * net.sizes[l + 1])); }
    for l in 0..nl { v.push((&net.b[l], net.sizes[l + 1])); }
    for k in 0..4 { for l in 0..nl { v.push((&net.mom[k * nl + l], if k < 2 { net.sizes[l] * net.sizes[l + 1] } else { net.sizes[l + 1] })); } }
    v
}
fn save_ckpt(g: &Gpu, net: &Net, path: &str, ep: u32, t: u32) {
    let tmp = format!("{path}.tmp"); let mut f = std::fs::File::create(&tmp).unwrap();
    use std::io::Write; f.write_all(&ep.to_le_bytes()).unwrap(); f.write_all(&t.to_le_bytes()).unwrap();
    for (b, n) in all_state(net) { f.write_all(bytemuck::cast_slice(&g.read(b, n))).unwrap(); }
    f.sync_all().unwrap(); std::fs::rename(tmp, path).unwrap();
}
fn load_ckpt(g: &Gpu, net: &Net, path: &str) -> (u32, u32) {
    let mut f = std::fs::File::open(path).unwrap(); let mut h = [0u8; 8]; f.read_exact(&mut h).unwrap();
    for (b, n) in all_state(net) { let mut v = vec![0f32; n]; f.read_exact(bytemuck::cast_slice_mut::<f32, u8>(&mut v)).unwrap(); g.q.write_buffer(b, 0, bytemuck::cast_slice(&v)); }
    (u32::from_le_bytes(h[..4].try_into().unwrap()), u32::from_le_bytes(h[4..].try_into().unwrap()))
}

fn adam_params(lr: f32, wd: f32, n: u32, t: u32) -> [u8; 32] {
    let (b1, b2) = (0.9f32, 0.999f32);
    let f = [lr, b1, b2, 1e-8, wd, 1.0 - b1.powi(t as i32), 1.0 - b2.powi(t as i32)];
    let mut out = [0u8; 32];
    out[..28].copy_from_slice(bytemuck::cast_slice(&f)); out[28..].copy_from_slice(&n.to_le_bytes()); out
}

struct Rng(u64);
impl Rng {
    fn u(&mut self) -> f64 { self.0 ^= self.0 << 13; self.0 ^= self.0 >> 7; self.0 ^= self.0 << 17; ((self.0 >> 11) as f64 + 0.5) / (1u64 << 53) as f64 }
    fn n(&mut self) -> f64 { (-2.0 * self.u().ln()).sqrt() * (2.0 * std::f64::consts::PI * self.u()).cos() }
}
fn init_w(sizes: &[usize], seed: u64) -> Vec<Vec<f32>> {
    let mut r = Rng(seed | 1); let nl = sizes.len() - 1;
    (0..nl).map(|l| { let sc = if l + 1 == nl { (1.0 / sizes[l] as f64).sqrt() * 0.5 } else { (2.0 / sizes[l] as f64).sqrt() };
        (0..sizes[l] * sizes[l + 1]).map(|_| (r.n() * sc) as f32).collect() }).collect()
}

fn read_f32(path: &str) -> Vec<f32> { let mut f = std::fs::File::open(path).unwrap(); let n = f.metadata().unwrap().len() as usize / 4; let mut v = vec![0f32; n]; f.read_exact(bytemuck::cast_slice_mut::<f32, u8>(&mut v)).unwrap(); v }
fn read_u32(path: &str) -> Vec<u32> { let mut b = vec![]; std::fs::File::open(path).unwrap().read_to_end(&mut b).unwrap(); bytemuck::cast_slice::<u8, u32>(&b).to_vec() }

fn set_tgt(g: &Gpu, net: &Net, t: &[f32]) { g.q.write_buffer(&net.tgt, 0, bytemuck::cast_slice(t)); }
fn set_batch(g: &Gpu, net: &Net, x: &[f32], y: &[u32]) {
    g.q.write_buffer(&net.x, 0, bytemuck::cast_slice(x)); g.q.write_buffer(&net.labels, 0, bytemuck::cast_slice(y));
}
fn step(g: &Gpu, net: &Net, lr: f32, wd: f32, t: u32) {
    for (k, &d) in [wd, 0.0].iter().enumerate() { g.q.write_buffer(&net.adam_u[k], 0, &adam_params(lr, d, 0, t)); }
    // n is per-tensor: patch via separate writes is impossible with a shared uniform, so n is bounded by array length in-kernel: we pass u32::MAX and rely on arrayLength guard below
    let mut ops: Vec<&Op> = net.fwd.iter().collect(); ops.push(if net.reg_k > 0 { &net.mse_train } else { &net.ce_train }); ops.extend(net.bwd.iter()); ops.extend(net.adam.iter());
    g.run(&ops);
}
fn eval_batch(g: &Gpu, net: &Net, x: &[f32], y: &[u32], tg: Option<&[f32]>, preds: &mut Vec<u32>) -> (f64, f64) {
    set_batch(g, net, x, y); if let Some(tg) = tg { set_tgt(g, net, tg); }
    let mut ops: Vec<&Op> = net.fwd.iter().collect(); ops.push(if net.reg_k > 0 { &net.mse_eval } else { &net.ce_eval }); g.run(&ops);
    let r = g.read(&net.rowout, 3 * net.bsz);
    preds.extend(r.iter().skip(2).step_by(3).map(|&v| v.to_bits()));
    (r.iter().step_by(3).map(|&v| v as f64).sum(), r.iter().skip(1).step_by(3).map(|&v| v as f64).sum())
}
fn eval_set(g: &Gpu, net: &Net, xs: &[f32], ys: &[u32], tgs: Option<&[f32]>, fp: usize, preds: &mut Vec<u32>) -> (f64, f64) {
    let b = net.bsz; let n = ys.len() / b * b; let (mut l, mut c) = (0.0, 0.0);
    for i in (0..n).step_by(b) { let (a, d) = eval_batch(g, net, &xs[i * fp..(i + b) * fp], &ys[i..i + b], tgs.map(|t| &t[i * net.sizes[net.sizes.len() - 1]..(i + b) * net.sizes[net.sizes.len() - 1]]), preds); l += a; c += d; }
    (l / n as f64 / std::f64::consts::LN_2, c / n as f64)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args[1] == "gradcheck" { return gradcheck(); }
    let mode: u32 = args[1].parse().unwrap(); let tag = args.get(7).cloned().unwrap_or(format!("m{mode}")); let h: usize = args[2].parse().unwrap(); let nh: usize = args[3].parse().unwrap(); let epochs: usize = args[4].parse().unwrap();
    let bsz: usize = args.get(5).map(|s| s.parse().unwrap()).unwrap_or(4096); let lr0: f32 = args.get(6).map(|s| s.parse().unwrap()).unwrap_or(2e-3);
    let meta: serde_free::Meta = serde_free::load(&format!("data/{tag}_meta.json"));
    let fp = meta.fp; let v = meta.v; let reg_k: u32 = args.get(8).map(|s| s.parse().unwrap()).unwrap_or(0);
    let mut sizes = vec![fp]; sizes.extend(std::iter::repeat(h).take(nh + 1)); sizes.push(v);
    eprintln!("sizes {:?}", sizes);
    let g = Gpu::new(); let net = build(&g, &sizes, bsz, &init_w(&sizes, 12345), reg_k);
    // training data is streamed from disk (pread per batch); only the held-out sets are loaded whole
    use std::os::unix::fs::FileExt;
    let fx = std::fs::File::open(format!("data/{tag}_train_x.bin")).unwrap();
    let ft = if reg_k > 0 { Some(std::fs::File::open(format!("data/{tag}_train_t.bin")).unwrap()) } else { None };
    let ntr = std::fs::metadata(format!("data/{tag}_train_y.bin")).unwrap().len() as usize / 4; let ntr = std::env::var("NTR").ok().map(|v| v.parse::<usize>().unwrap().min(ntr)).unwrap_or(ntr); let spe = ntr / bsz; let total = (epochs * spe) as f32;
    let (mut btt, ys) = (vec![0f32; bsz * v], vec![0u32; ntr.min(bsz * 100)]);
    let mut order: Vec<usize> = (0..spe).collect(); let mut rng = Rng(777);
    let (mut bx, mut by) = (vec![0f32; bsz * fp], vec![0u32; bsz]); let mut t = 0u32; let t0 = std::time::Instant::now();
    let ckp = format!("data/ckpt_{tag}{}.bin", std::env::var("RUNID").unwrap_or_default()); let mut ep0 = 0usize;
    if std::env::var("RESUME").is_ok() && std::path::Path::new(&ckp).exists() { let (e, tt) = load_ckpt(&g, &net, &ckp); ep0 = e as usize; t = tt; eprintln!("resumed from checkpoint: epoch {ep0}, step {t}"); }
    for ep in 0..epochs {
        for i in (1..order.len()).rev() { let j = (rng.u() * (i + 1) as f64) as usize; order.swap(i, j); }
        if ep < ep0 { continue; }
        let mut lsum = 0.0; let done = if ep == ep0 { (t as usize).saturating_sub(ep * spe) } else { 0 };
        for (si, &blk) in order.iter().enumerate() {
            if si < done { continue; }
            // batch = blk-th contiguous block of the pre-shuffled training set
            fx.read_exact_at(bytemuck::cast_slice_mut::<f32, u8>(&mut bx), (blk * bsz * fp * 4) as u64).unwrap(); by.fill(0);
            set_batch(&g, &net, &bx, &by); if let Some(f) = &ft { f.read_exact_at(bytemuck::cast_slice_mut::<f32, u8>(&mut btt), (blk * bsz * v * 4) as u64).unwrap(); set_tgt(&g, &net, &btt); } t += 1;
            let prog = t as f32 / total; let lr = if t < 200 { lr0 * t as f32 / 200.0 } else { lr0 * 0.5 * (1.0 + (std::f32::consts::PI * prog).cos()) };
            step(&g, &net, lr, 1e-4, t);
            if (si + 1) % 500 == 0 && si + 1 < spe { save_ckpt(&g, &net, &ckp, ep as u32, t); }
            if si % 100 == 99 { let r = g.read(&net.rowout, 3 * bsz); lsum = r.iter().step_by(3).map(|&x| x as f64).sum::<f64>() / bsz as f64 / std::f64::consts::LN_2;
                eprintln!("ep {ep} step {}/{} train_ce {:.3} bits  lr {:.2e}  {:.0}s", si + 1, spe, lsum, lr, t0.elapsed().as_secs_f32()); }
        }
        let _ = lsum; save_ckpt(&g, &net, &ckp, (ep + 1) as u32, t);
        if reg_k > 0 && std::env::var("VALEVERY").is_ok() {
            let r2 = |g: &Gpu, net: &Net, xs: &[f32], tt: &[f32]| -> f64 { let n = xs.len() / fp / bsz * bsz; let mut pr = vec![]; let yy = vec![0u32; n];
                let (l, _) = eval_set(g, net, &xs[..n * fp], &yy, Some(&tt[..n * v]), fp, &mut pr);
                let mut var = 0.0; for r_ in 0..n { for j in 0..reg_k as usize { var += (tt[r_ * v + j] as f64).powi(2); } } var /= (n * reg_k as usize) as f64;
                1.0 - l * std::f64::consts::LN_2 / reg_k as f64 / var };
            let nvt = (ntr.min(bsz * 25)).max(bsz); let mut xs = vec![0f32; nvt * fp]; fx.read_exact_at(bytemuck::cast_slice_mut::<f32, u8>(&mut xs), 0).unwrap();
            let mut tt = vec![0f32; nvt * v]; ft.as_ref().unwrap().read_exact_at(bytemuck::cast_slice_mut::<f32, u8>(&mut tt), 0).unwrap();
            let rtr = r2(&g, &net, &xs, &tt);
            let mut parts = vec![];
            for name in ["e20", "e21"] { let vx = read_f32(&format!("data/{tag}_{name}_x.bin")); let vt = read_f32(&format!("data/{tag}_{name}_t.bin")); parts.push(r2(&g, &net, &vx, &vt)); }
            println!("VAL {tag} ntr={ntr} H={h} L={nh} ep={} train_R2={rtr:.4} e20_R2={:.4} e21_R2={:.4}", ep + 1, parts[0], parts[1]);
        }
    }
    if let Some(f) = &ft { let nb = 100.min(spe); let n = nb * bsz; let mut pr = vec![];
        let mut xs = vec![0f32; n * fp]; fx.read_exact_at(bytemuck::cast_slice_mut::<f32, u8>(&mut xs), 0).unwrap(); let mut tt = vec![0f32; n * v]; f.read_exact_at(bytemuck::cast_slice_mut::<f32, u8>(&mut tt), 0).unwrap();
        let (l, _) = eval_set(&g, &net, &xs, &ys[..n], Some(&tt[..n * v]), fp, &mut pr);
        let mut var = 0.0; for r_ in 0..n { for j in 0..reg_k as usize { var += (tt[r_ * v + j] as f64).powi(2); } } var /= (n * reg_k as usize) as f64;
        let mse = l * std::f64::consts::LN_2 / reg_k as f64; println!("{tag} TRAIN-set (first {n} rows): MSE {mse:.5} vs {var:.5} -> R2 {:.4}", 1.0 - mse / var); }
    for name in ["e20", "e21"] {
        let tx = read_f32(&format!("data/{tag}_{name}_x.bin")); let ty = read_u32(&format!("data/{tag}_{name}_y.bin"));
        let tt: Option<Vec<f32>> = if reg_k > 0 { Some(read_f32(&format!("data/{tag}_{name}_t.bin"))) } else { None };
        let mut preds = vec![]; let (ce, acc) = eval_set(&g, &net, &tx, &ty, tt.as_deref(), fp, &mut preds);
        if let Some(tt) = &tt { let n = ty.len() / bsz * bsz; let mut var = 0.0; for r_ in 0..n { for j in 0..reg_k as usize { var += (tt[r_ * v + j] as f64).powi(2); } } var /= (n * reg_k as usize) as f64;
            let mse = ce * std::f64::consts::LN_2 / reg_k as f64; println!("{tag} {name}: regression MSE {mse:.5} vs target second moment {var:.5} -> R2 {:.4}", 1.0 - mse / var); continue; }
        std::fs::write(format!("data/pred_{tag}_{name}.bin"), bytemuck::cast_slice::<u32, u8>(&preds)).unwrap();
        println!("{tag} H={h} L={nh} epochs={epochs}: {name} test CE {ce:.3} bits/corner, exact next-edge acc {acc:.4}  ({}s)", t0.elapsed().as_secs());
    }
}

mod serde_free {
    pub struct Meta { pub fp: usize, pub v: usize }
    pub fn load(p: &str) -> Meta {
        let s = std::fs::read_to_string(p).unwrap();
        let get = |k: &str| -> usize { let i = s.find(&format!("\"{k}\": ")).unwrap() + k.len() + 4; s[i..].split(|c: char| !c.is_ascii_digit()).next().unwrap().parse().unwrap() };
        Meta { fp: get("Fp"), v: get("V") }
    }
}

// ---------------- gradient check vs f64 CPU reference ----------------
fn gelu64(z: f64) -> f64 { let u = 0.7978845608 * (z + 0.044715 * z * z * z); 0.5 * z * (1.0 + u.tanh()) }
fn gelu_d64(z: f64) -> f64 { let u = 0.7978845608 * (z + 0.044715 * z * z * z); let th = u.tanh(); 0.5 * (1.0 + th) + 0.5 * z * (1.0 - th * th) * 0.7978845608 * (1.0 + 3.0 * 0.044715 * z * z) }
fn gradcheck() {
    let sizes = [64usize, 64, 64, 64]; let b = 64usize; let nl = 3;
    let w0 = init_w(&sizes, 99); let mut r = Rng(5);
    let x: Vec<f32> = (0..b * 64).map(|_| r.n() as f32).collect(); let y: Vec<u32> = (0..b).map(|_| (r.u() * 64.0) as u32).collect();
    // CPU f64 reference
    let w: Vec<Vec<f64>> = w0.iter().map(|m| m.iter().map(|&v| v as f64).collect()).collect();
    let mut acts: Vec<Vec<f64>> = vec![x.iter().map(|&v| v as f64).collect()]; let mut zs = vec![];
    for l in 0..nl { let (i, o) = (sizes[l], sizes[l + 1]); let mut z = vec![0f64; b * o];
        for r_ in 0..b { for k in 0..i { let a = acts[l][r_ * i + k]; for c in 0..o { z[r_ * o + c] += a * w[l][k * o + c]; } } }
        acts.push(if l + 1 < nl { z.iter().map(|&v| gelu64(v)).collect() } else { z.clone() }); zs.push(z); }
    let lg = &zs[nl - 1]; let mut dz = vec![0f64; b * 64]; let mut loss = 0.0;
    for r_ in 0..b { let m = lg[r_ * 64..(r_ + 1) * 64].iter().cloned().fold(-1e30, f64::max); let s: f64 = lg[r_ * 64..(r_ + 1) * 64].iter().map(|&v| (v - m).exp()).sum();
        loss += s.ln() + m - lg[r_ * 64 + y[r_] as usize];
        for c in 0..64 { dz[r_ * 64 + c] = ((lg[r_ * 64 + c] - m).exp() / s - if c as u32 == y[r_] { 1.0 } else { 0.0 }) / b as f64; } }
    let mut dws = vec![vec![]; nl]; let mut dbs = vec![vec![]; nl]; let mut cur = dz;
    for l in (0..nl).rev() { let (i, o) = (sizes[l], sizes[l + 1]);
        let mut dw = vec![0f64; i * o]; for r_ in 0..b { for k in 0..i { let a = acts[l][r_ * i + k]; for c in 0..o { dw[k * o + c] += a * cur[r_ * o + c]; } } }
        let mut db = vec![0f64; o]; for r_ in 0..b { for c in 0..o { db[c] += cur[r_ * o + c]; } }
        if l > 0 { let mut da = vec![0f64; b * i]; for r_ in 0..b { for k in 0..i { for c in 0..o { da[r_ * i + k] += cur[r_ * o + c] * w[l][k * o + c]; } } }
            cur = (0..b * i).map(|j| da[j] * gelu_d64(zs[l - 1][j])).collect(); }
        dws[l] = dw; dbs[l] = db; }
    // GPU
    let g = Gpu::new(); let net = build(&g, &sizes, b, &w0, 0);
    set_batch(&g, &net, &x, &y);
    let mut ops: Vec<&Op> = net.fwd.iter().collect(); ops.push(&net.ce_train); ops.extend(net.bwd.iter()); g.run(&ops);
    let ro = g.read(&net.rowout, 3 * b); let gl: f64 = ro.iter().step_by(3).map(|&v| v as f64).sum();
    println!("loss gpu {gl:.5} cpu {loss:.5}");
    for l in 0..nl {
        let gw = g.read(&net.dw[l], sizes[l] * sizes[l + 1]); let gb = g.read(&net.db[l], sizes[l + 1]);
        let rel = |a: &[f32], bb: &[f64]| { let num: f64 = a.iter().zip(bb).map(|(&p, &q)| (p as f64 - q).powi(2)).sum::<f64>().sqrt(); let den: f64 = bb.iter().map(|q| q * q).sum::<f64>().sqrt(); num / den };
        println!("layer {l}: dW rel err {:.2e}  db rel err {:.2e}", rel(&gw, &dws[l]), rel(&gb, &dbs[l]));
    }
    // finite-difference sanity of the CPU reference itself on one weight of layer 0
    let fd = |dl: f64| -> f64 { let mut w2 = w.clone(); w2[0][3 * 64 + 5] += dl; let mut a = acts[0].clone();
        for l in 0..nl { let (i, o) = (sizes[l], sizes[l + 1]); let mut z = vec![0f64; b * o];
            for r_ in 0..b { for k in 0..i { for c in 0..o { z[r_ * o + c] += a[r_ * i + k] * w2[l][k * o + c]; } } }
            a = if l + 1 < nl { z.iter().map(|&v| gelu64(v)).collect() } else { z }; }
        let mut ls = 0.0; for r_ in 0..b { let m = a[r_ * 64..(r_ + 1) * 64].iter().cloned().fold(-1e30, f64::max); let s: f64 = a[r_ * 64..(r_ + 1) * 64].iter().map(|&v| (v - m).exp()).sum(); ls += s.ln() + m - a[r_ * 64 + y[r_] as usize]; } ls / b as f64 };
    let e = 1e-5; println!("finite-diff dL/dw0[3,5] {:.6e} vs analytic {:.6e}", (fd(e) - fd(-e)) / (2.0 * e), dws[0][3 * 64 + 5]);
}
