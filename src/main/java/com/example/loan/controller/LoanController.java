package com.example.loan.controller;

import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.stereotype.Controller;
import org.springframework.web.bind.annotation.*;

import com.example.loan.model.LoanApplication;
import com.example.loan.repository.LoanRepository;
import com.example.loan.service.RiskService;

@Controller
public class LoanController {

    @Autowired
    private LoanRepository repo;

    @Autowired
    private RiskService riskService;

    @PostMapping("/loan/apply")
    @ResponseBody
    public String applyLoan(LoanApplication loan) {

        String risk = riskService.calculateRisk(
                loan.getIncome(),
                loan.getLoanAmount(),
                loan.getCreditScore()
        );

        loan.setRiskLevel(risk);
        repo.save(loan);

        return "Application Submitted! Risk Level: " + risk;
    }
}