// helper (Node): syntax trees with tree-sitter and pairwise Dolos similarity.
// Uses the local Dolos install (SC_DOLOS, default ./dolos): @dodona/dolos-lib and the
// tree-sitter grammars of @dodona/dolos-parsers. No network access. Programs are parsed, never run.
//
//   node code/ast_dolos.mjs <manifest.json> <out_dir>
// manifest: [{id, lang: "c"|"cpp"|"java", path, group}]
// writes  <out_dir>/ast.jsonl   one line per file: {id, nodes, seq, shapes}
//           seq    = pre-order sequence of named node types (comments dropped; no identifier text)
//           shapes = distinct depth-2 and depth-3 subtree shapes (node types only)
//         <out_dir>/dolos.csv  group,left,right,similarity,longest,overlap for all pairs within a group
import { createRequire } from "module";
import { pathToFileURL } from "url";
import fs from "fs";
import path from "path";

const DOLOS = process.env.SC_DOLOS || "dolos";
const req = createRequire(path.join(DOLOS, "package.json"));
const Parser = req("tree-sitter");
const grammars = req("@dodona/dolos-parsers");
const { Dolos } = await import(pathToFileURL(path.join(DOLOS, "node_modules/@dodona/dolos-lib/dist/index.js")).href);

const [manifestPath, outDir] = process.argv.slice(2);
const man = JSON.parse(fs.readFileSync(manifestPath, "utf-8"));
fs.mkdirSync(outDir, { recursive: true });

const parsers = {};
for (const l of ["c", "cpp", "java"]) {
  const p = new Parser();
  p.setLanguage(grammars[l]);
  parsers[l] = p;
}

function parse(lang, text) {
  // callback input avoids the string-length limit of the native binding
  return parsers[lang].parse((i) => (i < text.length ? text.slice(i, i + 8192) : null));
}

// comments and boilerplate (includes, using, imports, package) are left out, as in the anonymised view
const SKIP = new Set(["comment", "line_comment", "block_comment", "preproc_include", "using_declaration",
  "import_declaration", "package_declaration"]);

function shapesOf(root) {
  const seq = [];
  const shapes = new Set();
  // iterative post-order computing depth-1..3 shapes; pre-order sequence collected on the way down
  const stack = [[root, false]];
  const memo = new Map();
  while (stack.length) {
    const [node, done] = stack.pop();
    if (!done) {
      if (SKIP.has(node.type)) continue;
      seq.push(node.type);
      stack.push([node, true]);
      for (let i = node.namedChildCount - 1; i >= 0; i--) stack.push([node.namedChild(i), false]);
    } else {
      const kids = [];
      for (let i = 0; i < node.namedChildCount; i++) {
        const m = memo.get(node.namedChild(i).id);
        if (m) kids.push(m);
      }
      const s1 = node.type;
      const s2 = kids.length ? `${s1}(${kids.map((k) => k[0]).join(",")})` : s1;
      const s3 = kids.length ? `${s1}(${kids.map((k) => k[1]).join(",")})` : s1;
      memo.set(node.id, [s1, s2, s3]);
      if (kids.length) {
        shapes.add("2:" + s2);
        shapes.add("3:" + s3);
      }
      for (let i = 0; i < node.namedChildCount; i++) memo.delete(node.namedChild(i).id);
    }
  }
  return { seq, shapes: [...shapes] };
}

const ast = fs.createWriteStream(path.join(outDir, "ast.jsonl"));
let n = 0;
for (const m of man) {
  const text = fs.readFileSync(m.path, "utf-8");
  let rec;
  try {
    const tree = parse(m.lang, text);
    const { seq, shapes } = shapesOf(tree.rootNode);
    rec = { id: m.id, nodes: seq.length, errors: tree.rootNode.hasError, seq: seq.join(" "), shapes };
  } catch (e) {
    rec = { id: m.id, nodes: 0, errors: true, seq: "", shapes: [], fail: String(e).slice(0, 200) };
  }
  ast.write(JSON.stringify(rec) + "\n");
  if (++n % 2000 === 0) console.log(new Date().toISOString(), "ast", n, "/", man.length);
}
await new Promise((r) => ast.end(r));

const groups = new Map();
for (const m of man) {
  const k = `${m.group}\u0001${m.lang}`;
  if (!groups.has(k)) groups.set(k, []);
  groups.get(k).push(m);
}
const out = fs.createWriteStream(path.join(outDir, "dolos.csv"));
out.write("group,left,right,similarity,longest,overlap\n");
let g = 0;
for (const [k, ms] of groups) {
  if (ms.length < 2) continue;
  const group = k.split("\u0001")[0];
  const byPath = new Map(ms.map((m) => [path.resolve(m.path), m.id]));
  try {
    const dolos = new Dolos({ language: ms[0].lang });
    const report = await dolos.analyzePaths(ms.map((m) => m.path));
    for (const p of report.allPairs()) {
      const a = byPath.get(path.resolve(p.leftFile.path));
      const b = byPath.get(path.resolve(p.rightFile.path));
      out.write(`${group},${a},${b},${p.similarity},${p.longest},${p.overlap}\n`);
    }
  } catch (e) {
    console.log("dolos failed", group, String(e).slice(0, 200));
  }
  if (++g % 100 === 0) console.log(new Date().toISOString(), "dolos groups", g, "/", groups.size);
}
await new Promise((r) => out.end(r));
console.log(new Date().toISOString(), "done");
