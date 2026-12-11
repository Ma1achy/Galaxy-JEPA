from pathlib import Path

root = Path(__file__).parent
source = (root.parent / 'EXP-0082' / 'repair.wgsl').read_text()
changes = [
    ('@group(0) @binding(3) var<storage, read_write> telemetry: array<vec4<u32>>;',
     '''@group(0) @binding(3) var<storage, read_write> telemetry: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read_write> staged_words: array<u32>;'''),
    ('const TEST_MAX_CAP: u32 = 128u;', 'const MAX_CAP: u32 = 4096u;'),
    ('var<workgroup> choices: array<u32, 128>;\n', ''),
    ('fn repair(@builtin(workgroup_id)', 'fn select_and_stage(@builtin(workgroup_id)'),
    ('let output_length = arrayLength(&stock_words);',
     'let output_length = min(arrayLength(&stock_words), arrayLength(&staged_words));'),
    ('descriptor.capacity > TEST_MAX_CAP', 'descriptor.capacity > MAX_CAP'),
    ('// Stage the selected words before verification. No global stock writes yet.',
     '// Stage the selected words in separate global storage. Stock is untouched.'),
    ('choices[dst] = (min(r.depth, 8190u) << 19u) | r.slot;',
     'staged_words[tile.write_start + dst] = (min(r.depth, 8190u) << 19u) | r.slot;'),
]
for old, new in changes:
    assert source.count(old) == 1
    source=source.replace(old,new)
i=source.index('  // The deliberately small witness verifies physical-slot uniqueness.')
source=source[:i]+'''  if (lane == 0u) {
    if (atomicLoad(&invalid) == 0u) {
      // Code 4 marks pending validation. No destination word has changed.
      telemetry[id] = vec4<u32>(4u, cut[0].wanted, depth_sweeps, cut[1].wanted);
    } else {
      telemetry[id] = vec4<u32>(2u, atomicLoad(&invalid), depth_sweeps, atomicLoad(&choice_count));
    }
  }
}
'''
(root / 'select-and-stage.wgsl').write_text(source)
