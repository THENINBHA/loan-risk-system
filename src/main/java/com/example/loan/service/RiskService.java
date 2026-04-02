package com.example.loan.service;

import org.springframework.stereotype.Service;

@Service
public class RiskService {

    public String calculateRisk(double income, double loanAmount, int creditScore) {

        if (creditScore > 750 && income > loanAmount * 0.5) {
            return "LOW RISK";
        } else if (creditScore > 600) {
            return "MEDIUM RISK";
        } else {
            return "HIGH RISK";
        }
    }
}