// Compile ThreatLog.sol with solc-js and write build/contracts/ThreatLog.json
// (ABI + bytecode) and app/ThreatLog_abi.json.
//
//   npm install --no-save solc@0.8.19
//   node scripts/compile_contract.js
//
// Settings: solc 0.8.19, optimizer on (200 runs), EVM version paris.
const fs = require("fs");
const path = require("path");
const solc = require("solc");

const root = path.resolve(__dirname, "..");
const source = fs.readFileSync(path.join(root, "ThreatLog.sol"), "utf8");

const input = {
  language: "Solidity",
  sources: { "ThreatLog.sol": { content: source } },
  settings: {
    optimizer: { enabled: true, runs: 200 },
    evmVersion: "paris",
    outputSelection: { "*": { "*": ["abi", "evm.bytecode.object"] } },
  },
};

const out = JSON.parse(solc.compile(JSON.stringify(input)));
const errors = (out.errors || []).filter((e) => e.severity === "error");
if (errors.length) {
  errors.forEach((e) => console.error(e.formattedMessage));
  process.exit(1);
}
(out.errors || []).forEach((e) => console.warn(e.formattedMessage));

const c = out.contracts["ThreatLog.sol"].ThreatLog;
const artifact = {
  contractName: "ThreatLog",
  compiler: { name: "solc", version: solc.version(), optimizer: { enabled: true, runs: 200 }, evmVersion: "paris" },
  abi: c.abi,
  bytecode: "0x" + c.evm.bytecode.object,
};
fs.mkdirSync(path.join(root, "build", "contracts"), { recursive: true });
fs.writeFileSync(path.join(root, "build", "contracts", "ThreatLog.json"), JSON.stringify(artifact, null, 2) + "\n");
fs.writeFileSync(path.join(root, "app", "ThreatLog_abi.json"), JSON.stringify(c.abi, null, 2) + "\n");
console.log("compiled with", solc.version(), "- bytecode bytes:", (artifact.bytecode.length - 2) / 2);
