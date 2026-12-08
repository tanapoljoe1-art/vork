use super::*;

#[test]
#[ignore = "requires supported GPU and pinned Slang; set VORK_GPU_TESTS=1"]
fn field_emitter_retries_share_the_selected_descriptor_budget() -> Result<()> {
    use vork_slang::registry::{LOOP_EXHAUSTED, LOOP_SITE_EMITTER_FIELD, LOOP_SITE_WORD};
    let renderer = crate::test_renderer()?;
    let entries = [pipelines::buffer_entry(
        0,
        wgpu::ShaderStages::COMPUTE,
        wgpu::BufferBindingType::Storage { read_only: false },
    )];
    let (pipeline, diagnostics) = medium::test_loop_pipeline(
        &renderer,
        include_str!("../tests/fixtures/gi-field/walk.slang"),
        &Default::default(),
        &entries,
        (1, 1, 1),
    )?;
    for (input, expected, exhausted) in [
        ([2u32, 0, 0, 0], [1, 3, 1, 1], false), // first root emits
        ([2, 1, 0, 0], [2, 4, 2, 1], false),    // second root emits
        ([2, 1, 1, 0], [2, 5, 0, 1], false),    // ordinary miss at the limit
        ([1, 1, 0, 0], [1, 4, 0, 1], true),     // second root exceeds the limit
    ] {
        let output = init(
            &renderer.device,
            "GI root visits",
            bytemuck::cast_slice(&input),
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        );
        let group = renderer
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout: &pipeline.get_bind_group_layout(0),
                entries: &[
                    entry(0, output.as_entire_binding()),
                    entry(1, diagnostics.as_entire_binding()),
                ],
            });
        let mut encoder = renderer.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        renderer.queue.submit([encoder.finish()]);
        assert_eq!(
            read_words(&renderer, &output, 0, 4)?,
            expected,
            "input {input:?}"
        );
        let words = read_words(&renderer, &diagnostics, 0, LOOP_SITE_WORD as usize + 1)?;
        let diagnostic = (words[0], words[LOOP_SITE_WORD as usize]);
        assert_eq!(
            diagnostic,
            if exhausted {
                (LOOP_EXHAUSTED, LOOP_SITE_EMITTER_FIELD)
            } else {
                (0, 0)
            }
        );
    }
    renderer.errors.check()
}
