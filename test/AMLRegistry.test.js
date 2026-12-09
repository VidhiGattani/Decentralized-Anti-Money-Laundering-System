const { expect } = require("chai");
const { ethers } = require("hardhat");
const { loadFixture } = require("@nomicfoundation/hardhat-toolbox/network-helpers");

describe("AMLRegistry", function () {
    
    async function deployFixture() {
        const [owner, backend, unauthorized] = await ethers.getSigners();
        const AMLRegistry = await ethers.getContractFactory("AMLRegistry");
        const registry = await AMLRegistry.deploy();
        await registry.waitForDeployment();
        return { registry, owner, backend, unauthorized };
    }
    
    describe("Deployment", function () {
        it("Should set the deployer as owner", async function () {
            const { registry, owner } = await loadFixture(deployFixture);
            expect(await registry.owner()).to.equal(owner.address);
        });
        
        it("Should initialize with zero transactions", async function () {
            const { registry } = await loadFixture(deployFixture);
            expect(await registry.totalTransactions()).to.equal(0);
            expect(await registry.suspiciousCount()).to.equal(0);
            expect(await registry.normalCount()).to.equal(0);
        });
    });
    
    describe("Recording Transactions", function () {
        it("Should record a normal transaction", async function () {
            const { registry, owner } = await loadFixture(deployFixture);
            
            const txHash = ethers.keccak256(ethers.toUtf8Bytes("tx_001"));
            const sender = ethers.Wallet.createRandom().address;
            const receiver = ethers.Wallet.createRandom().address;
            
            await registry.recordTransaction(
                txHash, sender, receiver,
                2500000, // ₹25,000 in paise
                200,     // Risk score: 0.200
                150,     // Anomaly score: 0.150
                250,     // Rule score: 0.250
                false    // Not suspicious
            );
            
            expect(await registry.totalTransactions()).to.equal(1);
            expect(await registry.normalCount()).to.equal(1);
            expect(await registry.suspiciousCount()).to.equal(0);
        });
        
        it("Should record a suspicious transaction and emit events", async function () {
            const { registry } = await loadFixture(deployFixture);
            
            const txHash = ethers.keccak256(ethers.toUtf8Bytes("tx_suspicious"));
            const sender = ethers.Wallet.createRandom().address;
            const receiver = ethers.Wallet.createRandom().address;
            
            await expect(
                registry.recordTransaction(
                    txHash, sender, receiver,
                    50000000, // ₹5,00,000 in paise
                    850,      // Risk score: 0.850
                    900,      // Anomaly score: 0.900
                    800,      // Rule score: 0.800
                    true      // Suspicious
                )
            )
            .to.emit(registry, "TransactionRecorded")
            .to.emit(registry, "SuspiciousActivityDetected");
            
            expect(await registry.suspiciousCount()).to.equal(1);
        });
        
        it("Should retrieve transaction details correctly", async function () {
            const { registry } = await loadFixture(deployFixture);
            
            const txHash = ethers.keccak256(ethers.toUtf8Bytes("tx_retrieve"));
            const sender = ethers.Wallet.createRandom().address;
            const receiver = ethers.Wallet.createRandom().address;
            
            await registry.recordTransaction(
                txHash, sender, receiver,
                1000000, 500, 600, 400, true
            );
            
            const tx = await registry.getTransaction(txHash);
            expect(tx.sender).to.equal(sender);
            expect(tx.receiver).to.equal(receiver);
            expect(tx.amount).to.equal(1000000);
            expect(tx.riskScore).to.equal(500);
            expect(tx.anomalyScore).to.equal(600);
            expect(tx.ruleScore).to.equal(400);
            expect(tx.isSuspicious).to.equal(true);
        });
        
        it("Should reject duplicate transaction hashes", async function () {
            const { registry } = await loadFixture(deployFixture);
            
            const txHash = ethers.keccak256(ethers.toUtf8Bytes("tx_duplicate"));
            const sender = ethers.Wallet.createRandom().address;
            const receiver = ethers.Wallet.createRandom().address;
            
            await registry.recordTransaction(
                txHash, sender, receiver, 100000, 100, 100, 100, false
            );
            
            await expect(
                registry.recordTransaction(
                    txHash, sender, receiver, 100000, 100, 100, 100, false
                )
            ).to.be.revertedWith("AMLRegistry: transaction already recorded");
        });
        
        it("Should reject zero address sender", async function () {
            const { registry } = await loadFixture(deployFixture);
            
            const txHash = ethers.keccak256(ethers.toUtf8Bytes("tx_zero"));
            const receiver = ethers.Wallet.createRandom().address;
            
            await expect(
                registry.recordTransaction(
                    txHash, ethers.ZeroAddress, receiver, 100000, 100, 100, 100, false
                )
            ).to.be.revertedWith("AMLRegistry: invalid sender");
        });
    });
    
    describe("Access Control", function () {
        it("Should reject unauthorized recording", async function () {
            const { registry, unauthorized } = await loadFixture(deployFixture);
            
            const txHash = ethers.keccak256(ethers.toUtf8Bytes("tx_unauth"));
            const sender = ethers.Wallet.createRandom().address;
            const receiver = ethers.Wallet.createRandom().address;
            
            await expect(
                registry.connect(unauthorized).recordTransaction(
                    txHash, sender, receiver, 100000, 100, 100, 100, false
                )
            ).to.be.revertedWith("AMLRegistry: caller is not authorized");
        });
        
        it("Should allow authorized backend to record", async function () {
            const { registry, owner, backend } = await loadFixture(deployFixture);
            
            // Set authorized backend
            await registry.setAuthorizedBackend(backend.address);
            
            const txHash = ethers.keccak256(ethers.toUtf8Bytes("tx_backend"));
            const sender = ethers.Wallet.createRandom().address;
            const receiver = ethers.Wallet.createRandom().address;
            
            await expect(
                registry.connect(backend).recordTransaction(
                    txHash, sender, receiver, 100000, 100, 100, 100, false
                )
            ).not.to.be.reverted;
        });
        
        it("Should only allow owner to change authorized backend", async function () {
            const { registry, unauthorized } = await loadFixture(deployFixture);
            
            await expect(
                registry.connect(unauthorized).setAuthorizedBackend(unauthorized.address)
            ).to.be.revertedWith("AMLRegistry: caller is not the owner");
        });
    });
    
    describe("Query Functions", function () {
        it("Should return suspicious transactions list", async function () {
            const { registry } = await loadFixture(deployFixture);
            
            // Record 3 transactions: 2 suspicious, 1 normal
            for (let i = 0; i < 3; i++) {
                const txHash = ethers.keccak256(ethers.toUtf8Bytes(`tx_query_${i}`));
                const sender = ethers.Wallet.createRandom().address;
                const receiver = ethers.Wallet.createRandom().address;
                const isSuspicious = i < 2; // First 2 are suspicious
                
                await registry.recordTransaction(
                    txHash, sender, receiver, 100000 * (i + 1),
                    isSuspicious ? 800 : 200,
                    isSuspicious ? 900 : 100,
                    isSuspicious ? 700 : 300,
                    isSuspicious
                );
            }
            
            const suspicious = await registry.getSuspiciousTransactions();
            expect(suspicious.length).to.equal(2);
            
            const all = await registry.getAllTransactions();
            expect(all.length).to.equal(3);
        });
        
        it("Should return correct statistics", async function () {
            const { registry } = await loadFixture(deployFixture);
            
            // Record mixed transactions
            for (let i = 0; i < 5; i++) {
                const txHash = ethers.keccak256(ethers.toUtf8Bytes(`tx_stats_${i}`));
                const sender = ethers.Wallet.createRandom().address;
                const receiver = ethers.Wallet.createRandom().address;
                
                await registry.recordTransaction(
                    txHash, sender, receiver, 100000,
                    500, 500, 500, i < 2 // First 2 suspicious
                );
            }
            
            const stats = await registry.getStats();
            expect(stats._total).to.equal(5);
            expect(stats._suspicious).to.equal(2);
            expect(stats._normal).to.equal(3);
        });
        
        it("Should revert for non-existent transaction", async function () {
            const { registry } = await loadFixture(deployFixture);
            
            const fakeHash = ethers.keccak256(ethers.toUtf8Bytes("nonexistent"));
            await expect(
                registry.getTransaction(fakeHash)
            ).to.be.revertedWith("AMLRegistry: transaction not found");
        });
    });
});
