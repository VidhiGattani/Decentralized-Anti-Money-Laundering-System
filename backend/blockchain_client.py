"""
Blockchain Client
Web3.py client for interacting with the deployed AMLRegistry smart contract.
"""

import json
import os
from web3 import Web3


class BlockchainClient:
    """Client for interacting with the AMLRegistry smart contract."""
    
    def __init__(self, rpc_url=None, contract_address=None, private_key=None):
        self.rpc_url = rpc_url or os.environ.get("LOCAL_RPC_URL", "http://127.0.0.1:8545")
        self.private_key = private_key or os.environ.get("PRIVATE_KEY", "")
        
        # Connect to blockchain
        self.w3 = Web3(Web3.HTTPProvider(self.rpc_url))
        self.connected = self.w3.is_connected()
        
        # Load contract config
        self.contract = None
        self.contract_address = contract_address
        
        if self.connected:
            self._load_contract()
    
    def _load_contract(self):
        """Load contract ABI and address from deployment config."""
        config_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "contract_deployment.json"
        )
        
        if os.path.exists(config_path):
            with open(config_path, 'r') as f:
                config = json.load(f)
            
            self.contract_address = config.get("contractAddress", self.contract_address)
            abi = config.get("abi", [])
            
            if self.contract_address and abi:
                self.contract = self.w3.eth.contract(
                    address=Web3.to_checksum_address(self.contract_address),
                    abi=abi
                )
                print(f"  Blockchain client connected to: {self.contract_address}")
    
    def is_connected(self):
        """Check if connected to the blockchain."""
        return self.connected and self.contract is not None
    
    def record_transaction(self, tx_id, sender, receiver, amount, 
                           risk_score, anomaly_score, rule_score, is_suspicious):
        """
        Record a transaction on the blockchain.
        
        Args:
            tx_id: Transaction identifier string
            sender: Sender Ethereum address
            receiver: Receiver Ethereum address 
            amount: Amount in paise (integer)
            risk_score: Hybrid risk score (0-1000)
            anomaly_score: ML anomaly score (0-1000)
            rule_score: Rule-based score (0-1000)
            is_suspicious: Boolean classification
            
        Returns:
            Transaction hash string, or None if failed
        """
        if not self.is_connected():
            return None
        
        try:
            # Create tx hash from tx_id
            tx_hash = Web3.keccak(text=tx_id)
            
            # Get account
            if self.private_key:
                account = self.w3.eth.account.from_key(self.private_key)
                sender_address = account.address
            else:
                sender_address = self.w3.eth.accounts[0]
            
            # Build transaction
            tx = self.contract.functions.recordTransaction(
                tx_hash,
                Web3.to_checksum_address(sender),
                Web3.to_checksum_address(receiver),
                int(amount),
                int(risk_score),
                int(anomaly_score),
                int(rule_score),
                is_suspicious
            ).build_transaction({
                'from': sender_address,
                'nonce': self.w3.eth.get_transaction_count(sender_address),
                'gas': 300000,
                'gasPrice': self.w3.eth.gas_price,
            })
            
            # Sign and send
            if self.private_key:
                signed = self.w3.eth.account.sign_transaction(tx, self.private_key)
                tx_hash_sent = self.w3.eth.send_raw_transaction(signed.raw_transaction)
            else:
                tx_hash_sent = self.w3.eth.send_transaction(tx)
            
            receipt = self.w3.eth.wait_for_transaction_receipt(tx_hash_sent)
            return receipt.transactionHash.hex()
            
        except Exception as e:
            print(f"Blockchain recording error: {e}")
            return None
    
    def get_transaction(self, tx_id):
        """Retrieve a transaction from the blockchain."""
        if not self.is_connected():
            return None
        
        try:
            tx_hash = Web3.keccak(text=tx_id)
            result = self.contract.functions.getTransaction(tx_hash).call()
            return {
                "sender": result[0],
                "receiver": result[1],
                "amount": result[2],
                "timestamp": result[3],
                "risk_score": result[4],
                "anomaly_score": result[5],
                "rule_score": result[6],
                "is_suspicious": result[7],
            }
        except Exception as e:
            print(f"Blockchain query error: {e}")
            return None
    
    def get_stats(self):
        """Get blockchain-stored statistics."""
        if not self.is_connected():
            return None
        
        try:
            stats = self.contract.functions.getStats().call()
            return {
                "total": stats[0],
                "suspicious": stats[1],
                "normal": stats[2],
            }
        except Exception as e:
            print(f"Blockchain stats error: {e}")
            return None
    
    def get_suspicious_transactions(self):
        """Get all suspicious transaction hashes from blockchain."""
        if not self.is_connected():
            return None
        
        try:
            return self.contract.functions.getSuspiciousTransactions().call()
        except Exception as e:
            print(f"Blockchain query error: {e}")
            return None
