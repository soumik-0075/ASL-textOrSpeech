package com.asl.dashboard.controller;

import com.asl.dashboard.service.ModelMetricsService;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.http.ResponseEntity;
import org.springframework.stereotype.Controller;
import org.springframework.ui.Model;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.ResponseBody;

import java.util.Map;

/**
 * Dashboard Controller
 * 
 * Serves the Thymeleaf dashboard template and REST endpoints
 * for model training metrics (K-Fold results, accuracy, confusion matrix).
 */
@Controller
public class DashboardController {

    @Autowired
    private ModelMetricsService metricsService;

    /**
     * Main dashboard page — renders the Thymeleaf template with
     * pre-loaded K-Fold metrics for server-side rendering.
     */
    @GetMapping("/")
    public String dashboard(Model model) {
        Map<String, Object> metrics = metricsService.loadMetrics();
        model.addAttribute("metrics", metrics);
        model.addAttribute("hasMetrics", !metrics.containsKey("error"));
        return "dashboard";
    }

    /**
     * REST endpoint: returns raw metrics JSON for AJAX/frontend consumption.
     */
    @GetMapping("/api/metrics")
    @ResponseBody
    public ResponseEntity<Map<String, Object>> getMetrics() {
        Map<String, Object> metrics = metricsService.loadMetrics();
        if (metrics.containsKey("error")) {
            return ResponseEntity.status(404).body(metrics);
        }
        return ResponseEntity.ok(metrics);
    }

    /**
     * Health check endpoint for monitoring.
     */
    @GetMapping("/api/health")
    @ResponseBody
    public Map<String, Object> health() {
        return Map.of(
                "status", "ok",
                "service", "asl-dashboard",
                "version", "1.0.0");
    }
}
