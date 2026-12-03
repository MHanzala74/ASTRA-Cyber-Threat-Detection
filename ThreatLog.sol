// SPDX-License-Identifier: MIT
pragma solidity ^0.8.19;

/**
 * ASTRA - ThreatLog
 *
 * Tamper-evident audit log for detections. The chain stores only hashes and a few
 * short labels; the full record (and the explanation) stay off-chain and are checked
 * against the stored hashes.
 *
 * Who may write: the owner and addresses the owner has added as writers.
 */
contract ThreatLog {
    struct Record {
        bytes32 recordHash;       // keccak256 of the canonical JSON audit record
        bytes32 explanationHash;  // keccak256 of the canonical explanation; 0x0 if none
        string  modelId;          // e.g. "xgb_shipped_cfg"
        string  modelVersion;     // e.g. "astra_v2"
        string  verdict;          // predicted class, e.g. "dos"
        bool    isThreat;
        uint64  timestamp;        // block timestamp
        address writer;           // account that wrote the record
    }

    Record[] private records;
    uint256 public threatCount;

    address public owner;
    mapping(address => bool) public isWriter;

    event RecordLogged(
        uint256 indexed id,
        bytes32 indexed recordHash,
        address indexed writer,
        string modelId,
        string verdict,
        bool isThreat
    );
    event WriterAdded(address indexed account);
    event WriterRemoved(address indexed account);

    modifier onlyOwner() {
        require(msg.sender == owner, "Not owner");
        _;
    }

    modifier onlyWriter() {
        require(isWriter[msg.sender], "Not an authorised writer");
        _;
    }

    constructor() {
        owner = msg.sender;
        isWriter[msg.sender] = true;
        emit WriterAdded(msg.sender);
    }

    function addWriter(address account) external onlyOwner {
        require(account != address(0), "Zero address");
        isWriter[account] = true;
        emit WriterAdded(account);
    }

    function removeWriter(address account) external onlyOwner {
        isWriter[account] = false;
        emit WriterRemoved(account);
    }

    function logRecord(
        bytes32 recordHash,
        bytes32 explanationHash,
        string calldata modelId,
        string calldata modelVersion,
        string calldata verdict,
        bool isThreat
    ) external onlyWriter returns (uint256 id) {
        require(recordHash != bytes32(0), "Empty record hash");
        id = records.length;
        records.push(Record({
            recordHash:      recordHash,
            explanationHash: explanationHash,
            modelId:         modelId,
            modelVersion:    modelVersion,
            verdict:         verdict,
            isThreat:        isThreat,
            timestamp:       uint64(block.timestamp),
            writer:          msg.sender
        }));
        if (isThreat) threatCount++;
        emit RecordLogged(id, recordHash, msg.sender, modelId, verdict, isThreat);
    }

    function getRecord(uint256 id) external view returns (Record memory) {
        require(id < records.length, "Record does not exist");
        return records[id];
    }

    function totalRecords() external view returns (uint256) {
        return records.length;
    }
}
