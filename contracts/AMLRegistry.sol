// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

/**
 * @title AMLRegistry
 * @dev Blockchain-based Anti-Money Laundering transaction registry.
 * Stores transaction records with their risk classification for immutable audit trails.
 * Part of the Hybrid AML Detection Framework research project.
 */
contract AMLRegistry {
    
    // ─── Data Structures ────────────────────────────────────────────────
    
    struct Transaction {
        bytes32 txHash;          // Unique transaction hash
        address sender;          // Sender address
        address receiver;        // Receiver address
        uint256 amount;          // Transaction amount (in paise, 1 INR = 100 paise)
        uint256 timestamp;       // Block timestamp
        uint256 riskScore;       // Hybrid risk score (0-1000, scaled from 0-1)
        uint256 anomalyScore;    // ML anomaly score (0-1000)
        uint256 ruleScore;       // Rule-based score (0-1000)
        bool isSuspicious;       // Final classification
        bool exists;             // Whether this record exists
    }
    
    // ─── State Variables ────────────────────────────────────────────────
    
    address public owner;
    address public authorizedBackend;
    
    mapping(bytes32 => Transaction) private transactions;
    bytes32[] private allTransactionHashes;
    bytes32[] private suspiciousTransactionHashes;
    
    uint256 public totalTransactions;
    uint256 public suspiciousCount;
    uint256 public normalCount;
    
    // ─── Events ─────────────────────────────────────────────────────────
    
    event TransactionRecorded(
        bytes32 indexed txHash,
        address indexed sender, 
        address indexed receiver,
        uint256 amount,
        uint256 riskScore,
        bool isSuspicious
    );
    
    event SuspiciousActivityDetected(
        bytes32 indexed txHash,
        uint256 riskScore,
        uint256 anomalyScore,
        uint256 ruleScore
    );
    
    event AuthorizedBackendUpdated(address indexed newBackend);
    
    // ─── Modifiers ──────────────────────────────────────────────────────
    
    modifier onlyOwner() {
        require(msg.sender == owner, "AMLRegistry: caller is not the owner");
        _;
    }
    
    modifier onlyAuthorized() {
        require(
            msg.sender == owner || msg.sender == authorizedBackend,
            "AMLRegistry: caller is not authorized"
        );
        _;
    }
    
    // ─── Constructor ────────────────────────────────────────────────────
    
    constructor() {
        owner = msg.sender;
        authorizedBackend = msg.sender;
    }
    
    // ─── Core Functions ─────────────────────────────────────────────────
    
    /**
     * @dev Record a new transaction with its AML classification.
     * @param _txHash Unique hash identifying the transaction
     * @param _sender Sender address
     * @param _receiver Receiver address
     * @param _amount Transaction amount in paise
     * @param _riskScore Hybrid risk score (0-1000)
     * @param _anomalyScore ML anomaly score (0-1000)
     * @param _ruleScore Rule-based score (0-1000)
     * @param _isSuspicious Whether the transaction is flagged as suspicious
     */
    function recordTransaction(
        bytes32 _txHash,
        address _sender,
        address _receiver,
        uint256 _amount,
        uint256 _riskScore,
        uint256 _anomalyScore,
        uint256 _ruleScore,
        bool _isSuspicious
    ) external onlyAuthorized {
        require(!transactions[_txHash].exists, "AMLRegistry: transaction already recorded");
        require(_sender != address(0), "AMLRegistry: invalid sender");
        require(_receiver != address(0), "AMLRegistry: invalid receiver");
        
        transactions[_txHash] = Transaction({
            txHash: _txHash,
            sender: _sender,
            receiver: _receiver,
            amount: _amount,
            timestamp: block.timestamp,
            riskScore: _riskScore,
            anomalyScore: _anomalyScore,
            ruleScore: _ruleScore,
            isSuspicious: _isSuspicious,
            exists: true
        });
        
        allTransactionHashes.push(_txHash);
        totalTransactions++;
        
        emit TransactionRecorded(
            _txHash, _sender, _receiver, _amount, _riskScore, _isSuspicious
        );
        
        if (_isSuspicious) {
            suspiciousTransactionHashes.push(_txHash);
            suspiciousCount++;
            
            emit SuspiciousActivityDetected(
                _txHash, _riskScore, _anomalyScore, _ruleScore
            );
        } else {
            normalCount++;
        }
    }
    
    // ─── Query Functions ────────────────────────────────────────────────
    
    /**
     * @dev Get full transaction details by hash.
     */
    function getTransaction(bytes32 _txHash) external view returns (
        address sender,
        address receiver,
        uint256 amount,
        uint256 timestamp,
        uint256 riskScore,
        uint256 anomalyScore,
        uint256 ruleScore,
        bool isSuspicious
    ) {
        require(transactions[_txHash].exists, "AMLRegistry: transaction not found");
        Transaction storage txn = transactions[_txHash];
        return (
            txn.sender,
            txn.receiver,
            txn.amount,
            txn.timestamp,
            txn.riskScore,
            txn.anomalyScore,
            txn.ruleScore,
            txn.isSuspicious
        );
    }
    
    /**
     * @dev Check if a transaction exists.
     */
    function transactionExists(bytes32 _txHash) external view returns (bool) {
        return transactions[_txHash].exists;
    }
    
    /**
     * @dev Get all suspicious transaction hashes.
     */
    function getSuspiciousTransactions() external view returns (bytes32[] memory) {
        return suspiciousTransactionHashes;
    }
    
    /**
     * @dev Get all transaction hashes.
     */
    function getAllTransactions() external view returns (bytes32[] memory) {
        return allTransactionHashes;
    }
    
    /**
     * @dev Get transaction count.
     */
    function getTransactionCount() external view returns (uint256) {
        return totalTransactions;
    }
    
    /**
     * @dev Get system statistics.
     */
    function getStats() external view returns (
        uint256 _total,
        uint256 _suspicious,
        uint256 _normal
    ) {
        return (totalTransactions, suspiciousCount, normalCount);
    }
    
    // ─── Admin Functions ────────────────────────────────────────────────
    
    /**
     * @dev Update the authorized backend address.
     */
    function setAuthorizedBackend(address _backend) external onlyOwner {
        require(_backend != address(0), "AMLRegistry: invalid address");
        authorizedBackend = _backend;
        emit AuthorizedBackendUpdated(_backend);
    }
}
