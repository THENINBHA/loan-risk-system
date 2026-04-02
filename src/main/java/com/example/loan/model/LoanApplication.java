package com.example.loan.model;

import jakarta.persistence.Entity;
import jakarta.persistence.GeneratedValue;
import jakarta.persistence.GenerationType;
import jakarta.persistence.Id;

@Entity
public class LoanApplication {

    @Id
    @GeneratedValue(strategy = GenerationType.IDENTITY)
    private Long id;

    private String name;
    private double income;
    private double loanAmount;
    private int creditScore;
    private String riskLevel;

    // ✅ GETTERS

    public double getIncome() {
        return income;
    }

    public double getLoanAmount() {
        return loanAmount;
    }

    public int getCreditScore() {
        return creditScore;
    }

    public String getRiskLevel() {
        return riskLevel;
    }

    public String getName() {
        return name;
    }

    // ✅ SETTERS

    public void setIncome(double income) {
        this.income = income;
    }

    public void setLoanAmount(double loanAmount) {
        this.loanAmount = loanAmount;
    }

    public void setCreditScore(int creditScore) {
        this.creditScore = creditScore;
    }

    public void setRiskLevel(String riskLevel) {
        this.riskLevel = riskLevel;
    }

    public void setName(String name) {
        this.name = name;
    }
}