"use strict";

// No import section. Guest has one fixed 64 KiB page and one integer function.
// probe(imageLength, promptLength) = image[0] + prompt[0] + both lengths.
const guest = Uint8Array.from([
  0x00, 0x61, 0x73, 0x6d, 1, 0, 0, 0,       // magic and version
  1, 7, 1, 0x60, 2, 0x7f, 0x7f, 1, 0x7f,   // one (i32, i32) -> i32 type
  3, 2, 1, 0,                              // one function of type 0
  5, 4, 1, 1, 1, 1,                        // one page of memory, maximum one
  7, 18, 2, 6, 109, 101, 109, 111, 114, 121, 2, 0,
            5, 112, 114, 111, 98, 101, 0, 0, // export memory and probe
  10, 21, 1, 19, 0,                        // code and no local declarations
      0x41, 0, 0x2d, 0, 0,                 // load unsigned image byte zero
      0x20, 0, 0x2d, 0, 0, 0x6a,           // add first prompt byte
      0x20, 0, 0x6a, 0x20, 1, 0x6a, 0x0b,  // add lengths and finish
]);

async function main() {
  const parts = [];
  let size = 0;
  for await (const part of process.stdin) {
    size += part.length;
    if (size > 65536) throw new Error("Request exceeds byte cap");
    parts.push(part);
  }
  const bytes = Buffer.concat(parts);
  const request = JSON.parse(bytes.toString("utf8"));
  if (Object.keys(request).sort().join(",") !== "image,nonce,prompt" ||
      typeof request.image !== "string" || typeof request.prompt !== "string" ||
      typeof request.nonce !== "string" || !/^[a-f0-9]{32}$/.test(request.nonce)) {
    throw new Error("Malformed anonymous request");
  }
  const image = Buffer.from(request.image, "base64");
  const prompt = Buffer.from(request.prompt, "utf8");
  if (image.toString("base64") !== request.image ||
      !image.subarray(0, 8).equals(Buffer.from([137, 80, 78, 71, 13, 10, 26, 10])) ||
      !prompt.length || image.length + prompt.length > 65536) {
    throw new Error("Malformed image or prompt");
  }
  const module = new WebAssembly.Module(guest);
  if (WebAssembly.Module.imports(module).length !== 0) throw new Error("Guest imports forbidden");
  const { exports: guestExports } = new WebAssembly.Instance(module);
  const memory = new Uint8Array(guestExports.memory.buffer);
  memory.set(image);
  memory.set(prompt, image.length);
  const witness = guestExports.probe(image.length, prompt.length);
  const { createHash } = require("node:crypto");
  const digest = (input) => createHash("sha256").update(input).digest("hex");
  process.stdout.write(JSON.stringify({
    nonce: request.nonce,
    request_sha256: digest(bytes),
    guest_sha256: digest(guest),
    witness,
  }) + "\n");
}

main().catch(() => {
  process.stderr.write("Manufactured judge rejected request\n");
  process.exitCode = 2;
});
