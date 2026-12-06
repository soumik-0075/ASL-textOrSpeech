package com.asl.dashboard;

import org.springframework.boot.SpringApplication;
import org.springframework.boot.autoconfigure.SpringBootApplication;

/**
 * ASL Dashboard — Spring Boot Entry Point
 * 
 * This application serves as the model metrics dashboard and companion
 * to the Flask-SocketIO real-time gateway. It provides:
 *   - REST API for K-Fold validation metrics
 *   - Thymeleaf-rendered dashboard UI
 *   - WebSocket proxy capability for the Python inference engine
 */
@SpringBootApplication
public class AslDashboardApplication {

    public static void main(String[] args) {
        SpringApplication.run(AslDashboardApplication.class, args);
    }
}
