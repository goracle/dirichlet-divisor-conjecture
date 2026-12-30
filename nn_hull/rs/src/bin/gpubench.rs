use wgpu::util::DeviceExt;
const SHADER: &str = r#"
@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> b: array<f32>;
@group(0) @binding(2) var<storage, read_write> c: array<f32>;
struct P { n: u32 };
@group(0) @binding(3) var<uniform> p: P;
var<workgroup> ta: array<f32, 256>;
var<workgroup> tb: array<f32, 256>;
@compute @workgroup_size(16,16)
fn main(@builtin(global_invocation_id) g: vec3<u32>, @builtin(local_invocation_id) l: vec3<u32>) {
  let n = p.n; var acc = 0.0;
  for (var t = 0u; t < n; t += 16u) {
    ta[l.y*16u+l.x] = a[g.y*n + t + l.x];
    tb[l.y*16u+l.x] = b[(t + l.y)*n + g.x];
    workgroupBarrier();
    for (var k = 0u; k < 16u; k++) { acc += ta[l.y*16u+k] * tb[k*16u+l.x]; }
    workgroupBarrier();
  }
  c[g.y*n + g.x] = acc;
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
        for _ in 0..reps { let mut p = e.begin_compute_pass(&Default::default()); p.set_pipeline(&pl); p.set_bind_group(0, &bg, &[]); p.dispatch_workgroups(n / 16, n / 16, 1); }
        q.submit([e.finish()]); dev.poll(wgpu::Maintain::Wait);
    };
    run(2);
    let t = std::time::Instant::now(); let reps = 20; run(reps); let dt = t.elapsed().as_secs_f64();
    println!("n={n} wgpu fp32 GFLOPS: {:.1}", reps as f64 * 2.0 * (n as f64).powi(3) / dt / 1e9);
}
