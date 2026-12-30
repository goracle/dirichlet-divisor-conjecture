use wgpu::util::DeviceExt;
const SHADER: &str = r#"
@group(0) @binding(0) var<storage, read> a: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> b: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> c: array<vec4<f32>>;
struct P { n: u32 };
@group(0) @binding(3) var<uniform> p: P;
var<workgroup> ta: array<f32, 1024>;      // [k][m], 16 x 64
var<workgroup> tb: array<vec4<f32>, 256>; // [k][n/4], 16 x 16
@compute @workgroup_size(16,16)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) l: vec3<u32>) {
  let n = p.n; let n4 = n / 4u;
  let t = l.y*16u + l.x;
  var acc: array<vec4<f32>, 4>;
  for (var i = 0u; i < 4u; i++) { acc[i] = vec4<f32>(0.0); }
  let arow = wg.y*64u + t/4u; let acol4 = t%4u;
  let bk = t/16u; let bcol4 = wg.x*16u + t%16u;
  for (var k0 = 0u; k0 < n; k0 += 16u) {
    let av = a[arow*n4 + k0/4u + acol4];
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
fn main() {
    let n: u32 = std::env::args().nth(1).map(|s| s.parse().unwrap()).unwrap_or(1024);
    let inst = wgpu::Instance::default();
    let ad = pollster::block_on(inst.request_adapter(&wgpu::RequestAdapterOptions::default())).expect("no adapter");
    println!("adapter: {:?}", ad.get_info());
    let (dev, q) = pollster::block_on(ad.request_device(&wgpu::DeviceDescriptor::default(), None)).unwrap();
    let nn = (n * n) as usize;
    let a: Vec<f32> = (0..nn).map(|i| ((i % 7) as f32) * 0.1).collect();
    let b: Vec<f32> = (0..nn).map(|i| ((i % 5) as f32) * 0.1).collect();
    let mk = |d: &[f32], u| dev.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: bytemuck::cast_slice(d), usage: u });
    let ba = mk(&a, wgpu::BufferUsages::STORAGE);
    let bb = mk(&b, wgpu::BufferUsages::STORAGE);
    let bc = dev.create_buffer(&wgpu::BufferDescriptor { label: None, size: (nn * 4) as u64, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC, mapped_at_creation: false });
    let bp = dev.create_buffer_init(&wgpu::util::BufferInitDescriptor { label: None, contents: bytemuck::bytes_of(&[n, 0u32, 0, 0]), usage: wgpu::BufferUsages::UNIFORM });
    let sm = dev.create_shader_module(wgpu::ShaderModuleDescriptor { label: None, source: wgpu::ShaderSource::Wgsl(SHADER.into()) });
    let pl = dev.create_compute_pipeline(&wgpu::ComputePipelineDescriptor { label: None, layout: None, module: &sm, entry_point: Some("main"), compilation_options: Default::default(), cache: None });
    let bg = dev.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &pl.get_bind_group_layout(0), entries: &[
        wgpu::BindGroupEntry { binding: 0, resource: ba.as_entire_binding() }, wgpu::BindGroupEntry { binding: 1, resource: bb.as_entire_binding() },
        wgpu::BindGroupEntry { binding: 2, resource: bc.as_entire_binding() }, wgpu::BindGroupEntry { binding: 3, resource: bp.as_entire_binding() }] });
    let run = |reps: u32| {
        let mut e = dev.create_command_encoder(&Default::default());
        for _ in 0..reps { let mut p = e.begin_compute_pass(&Default::default()); p.set_pipeline(&pl); p.set_bind_group(0, &bg, &[]); p.dispatch_workgroups(n / 64, n / 64, 1); }
        q.submit([e.finish()]); dev.poll(wgpu::Maintain::Wait);
    };
    run(2);
    let t = std::time::Instant::now(); let reps = 20; run(reps); let dt = t.elapsed().as_secs_f64();
    let rb = dev.create_buffer(&wgpu::BufferDescriptor { label: None, size: (nn * 4) as u64, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
    let mut e = dev.create_command_encoder(&Default::default()); e.copy_buffer_to_buffer(&bc, 0, &rb, 0, (nn * 4) as u64); q.submit([e.finish()]);
    let sl = rb.slice(..); sl.map_async(wgpu::MapMode::Read, |_| {}); dev.poll(wgpu::Maintain::Wait);
    let got: Vec<f32> = bytemuck::cast_slice(&sl.get_mapped_range()).to_vec();
    let mut maxerr = 0f64;
    for &(i, j) in &[(0usize, 0usize), (5, 77), (n as usize - 1, n as usize - 1), (123, 1000 % n as usize), (n as usize / 2, 3)] {
        let r: f64 = (0..n as usize).map(|k| a[i * n as usize + k] as f64 * b[k * n as usize + j] as f64).sum();
        maxerr = maxerr.max(((got[i * n as usize + j] as f64) - r).abs() / r.abs().max(1.0));
    }
    println!("max rel err on sampled entries: {maxerr:.2e}");
    println!("n={n} wgpu fp32 GFLOPS: {:.1}", reps as f64 * 2.0 * (n as f64).powi(3) / dt / 1e9);
}
