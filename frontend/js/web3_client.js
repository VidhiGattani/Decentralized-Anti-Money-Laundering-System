/**
 * AML Shield — Web3 / MetaMask / Sepolia Integration
 * Connects to MetaMask wallet and records suspicious transactions on-chain.
 */

// Sepolia chain config
const SEPOLIA_CHAIN_ID = "0xaa36a7"; // 11155111
const SEPOLIA_CHAIN_CONFIG = {
    chainId: SEPOLIA_CHAIN_ID,
    chainName: "Sepolia Testnet",
    rpcUrls: ["https://rpc.sepolia.org"],
    nativeCurrency: { name: "SepoliaETH", symbol: "ETH", decimals: 18 },
    blockExplorerUrls: ["https://sepolia.etherscan.io"],
};

// Contract ABI (minimal — just what we need)
const AML_REGISTRY_ABI = [
    "function recordTransaction(bytes32 txHash, address sender, address receiver, uint256 amount, uint256 riskScore, bool isSuspicious) external",
    "function getTransaction(bytes32 txHash) external view returns (address sender, address receiver, uint256 amount, uint256 riskScore, bool isSuspicious, uint256 timestamp)",
    "function getStatistics() external view returns (uint256 totalTransactions, uint256 suspiciousTransactions, uint256 totalAmount)",
    "event TransactionRecorded(bytes32 indexed txHash, address indexed sender, uint256 riskScore, bool isSuspicious)",
    "event SuspiciousActivity(bytes32 indexed txHash, address indexed sender, uint256 riskScore)"
];

// State
let web3Provider = null;
let signer = null;
let connectedAddress = null;
let amlContract = null;
let contractAddress = null;

// Try to load contract address from config
async function loadContractConfig() {
    try {
        const res = await fetch("js/contract_config.js");
        if (res.ok) {
            const text = await res.text();
            const match = text.match(/CONTRACT_ADDRESS\s*=\s*["']([^"']+)["']/);
            if (match) {
                contractAddress = match[1];
                console.log("Contract address loaded:", contractAddress);
            }
        }
    } catch (e) {
        console.log("No contract config found — wallet will connect without contract");
    }
}
loadContractConfig();

/**
 * Connect to MetaMask wallet
 */
async function connectWallet() {
    const btnText = document.getElementById("wallet-btn-text");
    const btn = document.getElementById("connect-wallet-btn");
    
    // Check if MetaMask is installed
    if (typeof window.ethereum === "undefined") {
        alert("MetaMask not detected!\n\nPlease install MetaMask browser extension:\nhttps://metamask.io/download/");
        return;
    }
    
    try {
        btnText.textContent = "Connecting...";
        btn.disabled = true;
        
        // Request accounts
        const accounts = await window.ethereum.request({
            method: "eth_requestAccounts"
        });
        
        if (accounts.length === 0) {
            throw new Error("No accounts returned");
        }
        
        connectedAddress = accounts[0];
        
        // Check network
        const chainId = await window.ethereum.request({ method: "eth_chainId" });
        
        if (chainId !== SEPOLIA_CHAIN_ID) {
            // Try to switch to Sepolia
            try {
                await window.ethereum.request({
                    method: "wallet_switchEthereumChain",
                    params: [{ chainId: SEPOLIA_CHAIN_ID }],
                });
            } catch (switchError) {
                // Chain not added — add it
                if (switchError.code === 4902) {
                    await window.ethereum.request({
                        method: "wallet_addEthereumChain",
                        params: [SEPOLIA_CHAIN_CONFIG],
                    });
                } else {
                    console.warn("Could not switch to Sepolia:", switchError.message);
                }
            }
        }
        
        // Initialize ethers provider
        web3Provider = new ethers.BrowserProvider(window.ethereum);
        signer = await web3Provider.getSigner();
        
        // Get balance
        const balance = await web3Provider.getBalance(connectedAddress);
        const ethBalance = parseFloat(ethers.formatEther(balance)).toFixed(4);
        
        // Update UI
        const shortAddr = `${connectedAddress.slice(0, 6)}...${connectedAddress.slice(-4)}`;
        btnText.textContent = `${shortAddr} (${ethBalance} ETH)`;
        btn.classList.add("connected");
        
        // Update blockchain status
        const blockchainStatus = document.getElementById("blockchain-status");
        blockchainStatus.className = "status-badge status-connected";
        blockchainStatus.querySelector(".status-text").textContent = "Sepolia: Connected";
        
        // Initialize contract if address is available
        if (contractAddress) {
            amlContract = new ethers.Contract(contractAddress, AML_REGISTRY_ABI, signer);
            console.log("AML Registry contract initialized at:", contractAddress);
        }
        
        // Listen for account/chain changes
        window.ethereum.on("accountsChanged", handleAccountChange);
        window.ethereum.on("chainChanged", () => window.location.reload());
        
        console.log("Wallet connected:", connectedAddress);
        
    } catch (err) {
        console.error("Wallet connection failed:", err);
        btnText.textContent = "Connect Wallet";
        btn.disabled = false;
        
        if (err.code === 4001) {
            alert("Connection rejected. Please approve the MetaMask request.");
        } else {
            alert(`Connection failed: ${err.message}`);
        }
        return;
    }
    
    btn.disabled = false;
}

/**
 * Handle MetaMask account change
 */
function handleAccountChange(accounts) {
    if (accounts.length === 0) {
        // Disconnected
        connectedAddress = null;
        const btnText = document.getElementById("wallet-btn-text");
        const btn = document.getElementById("connect-wallet-btn");
        btnText.textContent = "Connect Wallet";
        btn.classList.remove("connected");
    } else {
        connectedAddress = accounts[0];
        const shortAddr = `${connectedAddress.slice(0, 6)}...${connectedAddress.slice(-4)}`;
        document.getElementById("wallet-btn-text").textContent = shortAddr;
    }
}

/**
 * Record a suspicious transaction on-chain
 */
async function recordOnChain(txId, senderId, receiverId, amount, riskScore) {
    if (!amlContract || !signer) {
        console.log("Contract or signer not available — skipping on-chain recording");
        return null;
    }
    
    try {
        // Convert txId to bytes32
        const txHash = ethers.id(txId);
        
        // Use zero addresses as placeholders (real system would use actual wallet addresses)
        const senderAddr = ethers.zeroPadValue(ethers.toBeHex(ethers.id(senderId)), 20);
        const receiverAddr = ethers.zeroPadValue(ethers.toBeHex(ethers.id(receiverId)), 20);
        
        // Convert amount to wei (multiply by 1e18 for demonstration)
        const amountWei = ethers.parseEther(String(Math.min(amount / 100000, 1000)));
        
        // Risk score as integer (0-100)
        const riskScoreInt = Math.round(riskScore * 100);
        
        console.log("Recording on-chain:", { txHash, riskScoreInt });
        
        const tx = await amlContract.recordTransaction(
            txHash,
            senderAddr,
            receiverAddr,
            amountWei,
            riskScoreInt,
            true // isSuspicious
        );
        
        console.log("Transaction submitted:", tx.hash);
        const receipt = await tx.wait();
        console.log("Transaction confirmed:", receipt.hash);
        
        return receipt.hash;
        
    } catch (err) {
        console.error("On-chain recording failed:", err.message);
        return null;
    }
}

/**
 * Get on-chain statistics
 */
async function getOnChainStats() {
    if (!amlContract) return null;
    
    try {
        const stats = await amlContract.getStatistics();
        return {
            totalTransactions: Number(stats[0]),
            suspiciousTransactions: Number(stats[1]),
            totalAmount: ethers.formatEther(stats[2]),
        };
    } catch (err) {
        console.error("Failed to get on-chain stats:", err.message);
        return null;
    }
}
