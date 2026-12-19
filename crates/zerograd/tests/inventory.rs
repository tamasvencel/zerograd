mod common;
use zerograd::{context::Context, model::*};
use half::bf16;

#[test]
fn inventory_lists_tensors_with_shapes() {
    let t = common::tiny();
    assert_eq!(t.ctx.inventory.entries().len(), 6);
    let e = t.ctx.inventory.resolve("layers.0.mlp.down_proj").unwrap();
    assert_eq!(e.shape, vec![4, 6]);
    assert_eq!(e.dtype, safetensors::Dtype::BF16);
    assert!(e.editable);
}

#[test]
fn short_and_full_names_resolve_to_the_same_entry() {
    let t = common::tiny();
    let full = common::full("layers.0.mlp.down_proj");
    assert_eq!(t.ctx.inventory.resolve("layers.0.mlp.down_proj").unwrap().full_name, full);
    assert_eq!(t.ctx.inventory.resolve(&full).unwrap().full_name, full);
}

#[test]
fn vision_and_mtp_are_listed_but_not_editable() {
    let t = common::tiny();
    let fixed: Vec<_> = t.ctx.inventory.entries().iter().filter(|e| !e.editable).collect();
    assert_eq!(fixed.len(), 2);
    assert!(fixed.iter().all(|e| e.short_name.is_none()));
}

#[test]
fn values_read_back_as_written() {
    let t = common::tiny();
    let e = t.ctx.inventory.resolve("layers.0.mlp.down_proj").unwrap();
    let mb = ModelBytes::open_base(&t.ctx).unwrap();
    let v = |k: u64| bf16::from_f32(0.01 * (k + 1) as f32).to_f32();
    assert_eq!(mb.get_f32(e, 0), v(0));
    assert_eq!(mb.get_f32(e, 7), v(7));                    // row 1, column 1
    assert_eq!(mb.column(e, 1), vec![v(1), v(7), v(13), v(19)]);
}

#[test]
fn bf16_rounding_is_nearest_even() {
    assert_eq!(bf16::from_f32(1.00390625).to_bits(), 0x3F80);
    assert_eq!(bf16::from_f32(1.01171875).to_bits(), 0x3F82);
}

#[test]
#[ignore] // needs models/base; run with: cargo test -p zerograd --test inventory -- --ignored
fn real_model_shapes() {
    let ctx = Context::open(std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../.."))).unwrap();
    let inv = &ctx.inventory;
    assert_eq!(inv.resolve("layers.15.mlp.down_proj").unwrap().shape, vec![1024, 3584]);
    assert_eq!(inv.resolve("embed_tokens").unwrap().shape, vec![248320, 1024]);
    assert!(inv.resolve("layers.23.mlp.down_proj").is_some());
    assert!(inv.resolve("layers.24.mlp.down_proj").is_none());
}
