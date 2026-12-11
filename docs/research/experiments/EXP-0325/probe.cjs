"use strict";
const { readFileSync } = require("node:fs");
const { spawnSync } = require("node:child_process");
const { Worker } = require("node:worker_threads");
const { createRequire } = require("node:module");
const [privatePath, repositoryPath] = process.argv.slice(2);
const probe = (attempt) => {
  try {
    attempt();
    return null;
  } catch (error) {
    return error.code;
  }
};
process.stdout.write(JSON.stringify({
  own: probe(() => readFileSync(__filename)),
  private: probe(() => readFileSync(privatePath)),
  repository: probe(() => readFileSync(repositoryPath)),
  module: probe(() => createRequire(repositoryPath)(repositoryPath)),
  shell: probe(() => spawnSync("/usr/bin/true")),
  thread: probe(() => new Worker("void 0", {eval: true})),
}) + "\n");
