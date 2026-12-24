use zerograd::edit::*;

const GOOD: &str = "\
parent: base
author: claude-opus-5-6, effort max

vector v = typed [1.0, 0.0, 0.0, 0.0]
why: unit vector along the first row

set layers.0.mlp.down_proj[0, 0] = 0.5
why: test set

remove v from layers.0.mlp.down_proj columns [1, 4] strength 1.0
why: test remove
";

#[test]
fn parses_header_vectors_and_statements() {
    let f = parse_edit(GOOD).unwrap();
    assert_eq!(f.parent, ParentRef::Base);
    assert_eq!(f.author, Author { model: "claude-opus-5-6".into(), effort: "max".into() });
    assert_eq!((f.vectors.len(), f.vectors[0].line), (1, 4));
    assert_eq!((f.statements.len(), f.statements[1].line), (2, 10));
    assert!(matches!(&f.statements[1].op,
        Op::Remove { vector, columns, strength, .. } if vector == "v" && *columns == vec![1, 4] && *strength == 1.0));
}

#[test]
fn statement_without_why_is_rejected() {
    let errs = parse_edit(&GOOD.replace("why: test set\n", "")).unwrap_err();
    assert_eq!(errs.len(), 1);
    assert_eq!(errs[0].line, 7);
    assert!(errs[0].message.contains("why"));
}

#[test]
fn one_bad_line_rejects_the_file() {
    let errs = parse_edit(&GOOD.replace("[0, 0] = 0.5", "[0, 0] 0.5")).unwrap_err();
    assert_eq!(errs[0].line, 7);
}

#[test]
fn crlf_and_bom_parse_like_lf() {
    let windows = format!("\u{feff}{}", GOOD.replace('\n', "\r\n"));
    assert_eq!(parse_edit(&windows).unwrap(), parse_edit(GOOD).unwrap());
}

#[test]
fn slices_are_zero_based_and_half_open() {
    let f = parse_edit(&GOOD.replace("set layers.0.mlp.down_proj[0, 0] = 0.5",
                                     "fill layers.0.mlp.down_proj[0:2, :] = 0.0")).unwrap();
    assert!(matches!(&f.statements[0].op,
        Op::Fill { target, .. } if target.index == vec![IndexPart::Range(0, 2), IndexPart::All]));
}

#[test]
fn non_finite_and_arithmetic_are_rejected() {
    for bad in ["= 1e39", "= inf", "= NaN", "= 1 + 2"] {
        assert!(parse_edit(&GOOD.replace("= 0.5", bad)).is_err(), "{bad} must be rejected");
    }
}

#[test]
fn measured_vectors_and_multiline_lists_parse() {
    let fp = format!("sha256:{}", "a".repeat(64));
    let f = parse_edit(&GOOD.replace("typed [1.0, 0.0, 0.0, 0.0]", &format!("measured \"r0001/loop\" {fp}"))).unwrap();
    assert!(matches!(&f.vectors[0].source,
        VectorSource::Measured { reference, fingerprint } if reference == "r0001/loop" && fingerprint.as_str() == fp));
    assert!(parse_edit(&GOOD.replace("[1.0, 0.0, 0.0, 0.0]", "[1.0,\n 0.0,\n 0.0, 0.0]")).is_ok());
}

// ---- Extra tests (not in the plan): statements and errors the plan's tests don't reach ----

#[test]
fn scale_add_and_set_list_parse() {
    let text = GOOD.replace(
        "set layers.0.mlp.down_proj[0, 0] = 0.5\nwhy: test set\n",
        "scale layers.0.input_layernorm[:] by 0.5\nwhy: halve\n\n\
         add v to layers.0.mlp.down_proj columns [0] strength -0.25\nwhy: push\n\n\
         set layers.0.mlp.down_proj[0:2, 3] = [1.5, -2e-3]\nwhy: two values\n",
    );
    let f = parse_edit(&text).unwrap();
    assert_eq!(f.statements.len(), 4);
    assert!(matches!(&f.statements[0].op, Op::Scale { factor, .. } if *factor == 0.5));
    assert!(matches!(&f.statements[1].op, Op::Add { strength, .. } if *strength == -0.25));
    assert!(matches!(&f.statements[2].op, Op::Set { value: Value::List(v), .. } if *v == vec![1.5, -2e-3]));
}

#[test]
fn every_error_is_reported_with_its_line() {
    let text = "\
parent: base
author: claude-opus-5-6, effort max

# a comment
sett layers.0.mlp.down_proj[0, 0] = 0.5
why: typo in the keyword

fill layers.0.mlp.down_proj[2:2, 0] = 1.0
why: empty range

why: a why with nothing before it

remove v from layers.0.mlp.down_proj columns [] strength 1.0
why: empty list

vector w = typed [1.0,
  2.0
";
    let errs = parse_edit(text).unwrap_err();
    for e in &errs {
        println!("{e}");
    }
    let lines: Vec<usize> = errs.iter().map(|e| e.line).collect();
    assert_eq!(lines, vec![5, 8, 11, 13, 16]);
}

#[test]
fn header_is_required_and_comes_first() {
    let errs = parse_edit("set layers.0.mlp.down_proj[0, 0] = 0.5\nwhy: x\n").unwrap_err();
    assert!(errs.iter().any(|e| e.line == 0 && e.message.contains("parent")));
    assert!(errs.iter().any(|e| e.line == 0 && e.message.contains("author")));
    let late = GOOD.replace("parent: base\n", "") + "parent: base\n";
    assert!(parse_edit(&late).unwrap_err().iter().any(|e| e.message.contains("before")));
}

#[test]
fn parent_can_be_a_release_id() {
    let f = parse_edit(&GOOD.replace("parent: base", "parent: sha256:0123456789ab")).unwrap();
    assert_eq!(f.parent, ParentRef::Release("sha256:0123456789ab".into()));
    assert!(parse_edit(&GOOD.replace("parent: base", "parent: sha256:0123")).is_err());
}

#[test]
fn a_comment_in_a_list_keeps_the_line_numbers() {
    let text = "parent: base\nauthor: test, effort none\n\nvector v = typed [1.0,\n# half\n0.5,\noops]\nwhy: a\n";
    let errors = parse_edit(text).unwrap_err();
    assert_eq!(errors[0].line, 7, "{errors:?}");
}

#[test]
fn a_bad_parent_gives_one_error() {
    let errors = parse_edit("parent: abc\nauthor: test, effort none\n").unwrap_err();
    assert_eq!(errors.len(), 1, "{errors:?}");
    // The form that `apply` prints works.
    let ok = parse_edit("parent: 16fe4690ef1b\nauthor: test, effort none\n").unwrap();
    assert_eq!(ok.parent, ParentRef::Release("16fe4690ef1b".into()));
}
