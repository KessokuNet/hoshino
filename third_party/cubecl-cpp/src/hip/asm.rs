use cubecl_core::ir::{dialect::InlineAsmOp, interfaces::TypedExt, rewrite::visit_all_ops_of_type, types::PointerType};
use pliron::{context::Context, operation::Operation, r#type::Typed, value::Value};

use crate::{
    shared::{CppValue, operation::OpToCPP, ty::TypeExtCPP},
    target::Hip,
};

use super::extension::gcn_helper;

/// Inline assembly on HIP names a device helper instead of an instruction.
///
/// gfx8 has no int8 dot product, and the instructions the expert kernels need (`v_mad_i32_i24`,
/// `v_sad_u8`, the bitfield extracts) are written once as `__device__` helpers by
/// `compile_gcn_extensions` and called from the kernel body. The asm string is that call with the
/// operand names substituted in; the op's result is the call's return value and is not named in the
/// template.
#[pliron::derive::op_interface_impl]
impl OpToCPP<Hip> for InlineAsmOp {
    fn to_cpp(&self, ctx: &Context) -> String {
        let template = self.asm(ctx).as_str().to_owned();
        let inputs = self.inputs(ctx);
        let results = self.results(ctx);
        let mut registers: Vec<String> = results.iter().map(|v| v.name(ctx).to_string()).collect();
        // A value that was written inside a branch reaches the op as a pointer to its slot, so the
        // call has to load it; the helpers all take values, never addresses.
        registers.extend(inputs.iter().map(|v| match v.get_type(ctx).deref(ctx).downcast_ref::<PointerType>() {
            Some(_) => format!("*{}", v.name(ctx)),
            None => v.name(ctx).to_string(),
        }));

        let call =
            substitute_placeholders(&strip_result_slot(&template), &registers, results.len());
        match results.as_slice() {
            [] => format!("{call};\n"),
            [one] => format!("{} = {call};\n", one.fmt_left(ctx)),
            _ => panic!(
                "a HIP asm op with {} results has no single return value",
                results.len()
            ),
        }
    }
}

/// Drop the result slot a HIP template writes as its first argument.
///
/// The asm macro requires every operand to be named in the template, the result included, but the
/// C++ helper returns its value instead of taking an out parameter. A template therefore spells the
/// call as `name({out}, ...)`, and the result slot is removed here; the assignment comes from the op.
fn strip_result_slot(template: &str) -> String {
    let Some(open) = template.find('(') else {
        return template.to_string();
    };
    let Some(close) = template.rfind(')') else {
        return template.to_string();
    };
    let args = &template[open + 1..close];
    let (first, rest) = match args.find(',') {
        Some(comma) => (&args[..comma], &args[comma + 1..]),
        None => (args, ""),
    };
    if first.trim() != "$0" {
        return template.to_string();
    }
    format!(
        "{}({}){}",
        &template[..open],
        rest.trim_start(),
        &template[close + 1..]
    )
}

/// Replace every `$idx` in the template with the C++ name of operand `idx`.
///
/// Results come first in the numbering, so the inputs after them are what the template has to name.
/// A `$` that no digit follows is left where it is; a name no operand answers, or an input the
/// template never mentions, is a disagreement between the two and panics.
fn substitute_placeholders(template: &str, registers: &[String], results: usize) -> String {
    let mut named = vec![false; registers.len()];
    for seen in named.iter_mut().take(results) {
        *seen = true;
    }
    let mut out = String::with_capacity(template.len());
    let mut rest = template;

    while let Some(at) = rest.find('$') {
        out.push_str(&rest[..at]);
        let after = &rest[at + 1..];
        let digits = after
            .find(|c: char| !c.is_ascii_digit())
            .unwrap_or(after.len());
        let (index, tail) = after.split_at(digits);
        match index.parse::<usize>() {
            Err(_) => out.push('$'),
            Ok(idx) => match registers.get(idx) {
                Some(register) => {
                    out.push_str(register);
                    named[idx] = true;
                }
                None => panic!(
                    "HIP asm {template:?} names operand ${idx}, but the op has {} operand(s).",
                    registers.len()
                ),
            },
        }
        rest = tail;
    }
    out.push_str(rest);

    if let Some(idx) = named.iter().position(|seen| !seen) {
        panic!("Tried substituting operand ${idx} in HIP asm {template:?}, but it was not named.")
    }
    out
}

/// The helpers a module's asm ops call, each defined once before the first kernel.
pub fn compile_gcn_extensions(ctx: &Context, module: pliron::context::Ptr<Operation>) -> String {
    let mut ops: Vec<InlineAsmOp> = Vec::new();
    visit_all_ops_of_type::<InlineAsmOp, _>(ctx, &mut ops, module, |ctx, ops, op| ops.push(op));

    let mut names: Vec<String> = Vec::new();
    for op in &ops {
        let name = helper_name(op.asm(ctx).as_str()).to_string();
        if !name.is_empty() && !names.contains(&name) {
            names.push(name);
        }
    }
    names.iter().filter_map(|name| gcn_helper(name)).collect()
}

/// The called function's name at the head of the template, empty when the template is not a call.
fn helper_name(template: &str) -> &str {
    let head = template.split('(').next().unwrap_or("").trim();
    if head.starts_with("hin_") { head } else { "" }
}

#[allow(dead_code)]
fn _unused(_: &Value) {}
