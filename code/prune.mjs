// helper (Node): strip personal templates - keep only code reachable from main.
// tree-sitter grammars from the local Dolos install (SC_DOLOS, default ./dolos). Parsed, never run.
//
//   node code/prune.mjs <manifest.json> <out_dir>
// manifest: [{id, lang: "c"|"cpp"|"java", path}]   (inputs: comments removed, non-ASCII replaced, by the caller)
// writes <out_dir>/<id>.<ext> (pruned source) and <out_dir>/prune.jsonl {id, orig, kept, removed_items, ok}
//
// C/C++: top-level items (also inside namespaces) that DEFINE a name - function definitions (also templates),
// macros (#define), struct/class/union/enum definitions - are kept only if reachable from main through
// the identifiers they use; every other top-level item (globals, using, typedefs, ...) is kept and its
// identifiers seed the search. Operator overloads are always kept.
// Java: method declarations are kept only if reachable from main (by name); all else is kept.
import { createRequire } from "module";
import fs from "fs";
import path from "path";

const DOLOS = process.env.SC_DOLOS || "dolos";
const req = createRequire(path.join(DOLOS, "package.json"));
const Parser = req("tree-sitter");
const grammars = req("@dodona/dolos-parsers");
const [manifestPath, outDir] = process.argv.slice(2);
const man = JSON.parse(fs.readFileSync(manifestPath, "utf-8"));
fs.mkdirSync(outDir, { recursive: true });
const parsers = {};
for (const l of ["c", "cpp", "java"]) {
  const p = new Parser();
  p.setLanguage(grammars[l]);
  parsers[l] = p;
}
const IDENT = new Set(["identifier", "field_identifier", "type_identifier", "namespace_identifier"]);

function idents(node, text, out = new Set()) {
  const stack = [node];
  while (stack.length) {
    const n = stack.pop();
    if (IDENT.has(n.type)) out.add(text.slice(n.startIndex, n.endIndex));
    for (let i = 0; i < n.childCount; i++) stack.push(n.child(i));
  }
  return out;
}

function funcName(fn, text) {
  let d = fn.childForFieldName("declarator");
  while (d && d.type !== "function_declarator") d = d.childForFieldName("declarator") || d.namedChild(0);
  if (!d) return null;
  let n = d.childForFieldName("declarator");
  if (!n) return null;
  if (n.type === "qualified_identifier") {
    while (n.childForFieldName("name") && n.type === "qualified_identifier") n = n.childForFieldName("name");
  }
  if (n.type === "operator_name" || n.type === "destructor_name") return null; // always kept
  return text.slice(n.startIndex, n.endIndex);
}

function typeDefName(node, text) {
  // struct/class/union/enum definition with a body; node may be the specifier or a declaration around it
  const spec = ["struct_specifier", "class_specifier", "union_specifier", "enum_specifier"];
  let s = spec.includes(node.type) ? node : null;
  if (!s) {
    for (let i = 0; i < node.namedChildCount; i++) if (spec.includes(node.namedChild(i).type)) s = node.namedChild(i);
    if (s && node.childForFieldName("declarator")) return null; // `struct S {..} s;` declares a variable: keep
  }
  if (!s || !s.childForFieldName("body")) return null;
  const nm = s.childForFieldName("name");
  return nm ? text.slice(nm.startIndex, nm.endIndex) : null;
}

function cItems(root, text) {
  const items = [];
  const visit = (parent) => {
    for (let i = 0; i < parent.namedChildCount; i++) {
      let n = parent.namedChild(i);
      if (n.type === "namespace_definition" && n.childForFieldName("body")) { visit(n.childForFieldName("body")); continue; }
      if (n.type === "linkage_specification" && n.childForFieldName("body")) { visit(n.childForFieldName("body")); continue; }
      let inner = n.type === "template_declaration" ? n.namedChildren.find((c) => c.type !== "template_parameter_list") : n;
      let name = null;
      if (inner && inner.type === "function_definition") name = funcName(inner, text);
      else if (n.type === "preproc_def" || n.type === "preproc_function_def") {
        const nm = n.childForFieldName("name");
        name = nm ? text.slice(nm.startIndex, nm.endIndex) : null;
      } else if (inner) name = typeDefName(inner, text);
      items.push({ node: n, name, uses: idents(n, text) });
    }
  };
  visit(root);
  return items;
}

function javaItems(root, text) {
  const items = [];
  const methods = [];
  const stack = [root];
  while (stack.length) {
    const n = stack.pop();
    if (n.type === "method_declaration") {
      const nm = n.childForFieldName("name");
      methods.push({ node: n, name: nm ? text.slice(nm.startIndex, nm.endIndex) : null, uses: idents(n, text) });
      continue;
    }
    for (let i = 0; i < n.childCount; i++) stack.push(n.child(i));
  }
  // everything outside methods seeds the search
  const rest = idents(root, text);
  return { methods, rest };
}

function prune(lang, text) {
  const tree = parsers[lang].parse((i) => (i < text.length ? text.slice(i, i + 8192) : null));
  let drop = [];
  if (lang === "java") {
    const { methods } = javaItems(tree.rootNode, text);
    const byName = new Map();
    for (const m of methods) { if (!byName.has(m.name)) byName.set(m.name, []); byName.get(m.name).push(m); }
    // seeds: identifiers outside method bodies, plus main
    const outside = new Set();
    const inMethod = new Set(methods.map((m) => m.node.id));
    const st = [tree.rootNode];
    while (st.length) {
      const n = st.pop();
      if (inMethod.has(n.id)) continue;
      if (IDENT.has(n.type)) outside.add(text.slice(n.startIndex, n.endIndex));
      for (let i = 0; i < n.childCount; i++) st.push(n.child(i));
    }
    const keep = new Set();
    const work = ["main", ...outside];
    const seen = new Set();
    while (work.length) {
      const w = work.pop();
      if (seen.has(w)) continue;
      seen.add(w);
      for (const m of byName.get(w) || []) if (!keep.has(m)) { keep.add(m); for (const u of m.uses) work.push(u); }
    }
    drop = methods.filter((m) => !keep.has(m) && m.name !== null).map((m) => m.node);
  } else {
    const items = cItems(tree.rootNode, text);
    const byName = new Map();
    for (const it of items) if (it.name !== null) { if (!byName.has(it.name)) byName.set(it.name, []); byName.get(it.name).push(it); }
    const keep = new Set(items.filter((it) => it.name === null || it.name === "main"));
    const work = [];
    for (const it of keep) for (const u of it.uses) work.push(u);
    const seen = new Set();
    while (work.length) {
      const w = work.pop();
      if (seen.has(w)) continue;
      seen.add(w);
      for (const it of byName.get(w) || []) if (!keep.has(it)) { keep.add(it); for (const u of it.uses) work.push(u); }
    }
    if (!items.some((it) => it.name === "main")) return { text, removed: 0, ok: false };
    drop = items.filter((it) => !keep.has(it)).map((it) => it.node);
  }
  drop.sort((a, b) => b.startIndex - a.startIndex);
  let out = text;
  for (const n of drop) out = out.slice(0, n.startIndex) + out.slice(n.endIndex);
  return { text: out.replace(/\n\s*\n+/g, "\n"), removed: drop.length, ok: true };
}

const log = fs.createWriteStream(path.join(outDir, "prune.jsonl"));
let k = 0;
for (const m of man) {
  const text = fs.readFileSync(m.path, "utf-8");
  let r;
  try { r = prune(m.lang, text); } catch (e) { r = { text, removed: 0, ok: false }; }
  fs.writeFileSync(path.join(outDir, `${m.id}.${m.lang}`), r.text, "utf-8");
  log.write(JSON.stringify({ id: m.id, orig: text.length, kept: r.text.length, removed_items: r.removed, ok: r.ok }) + "\n");
  if (++k % 5000 === 0) console.log(new Date().toISOString(), "pruned", k, "/", man.length);
}
await new Promise((r) => log.end(r));
console.log(new Date().toISOString(), "done", k);
