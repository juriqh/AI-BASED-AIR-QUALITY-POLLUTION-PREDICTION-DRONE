# AI-BASED-AIR-QUALITY-POLLUTION-PREDICTION-DRONE

An autonomous drone system that monitors air pollutants and predicts PM2.5/PM10 levels using an onboard AI model.  
Built using **PX4**, **ROS 2**, **Gazebo**, and a **Random Forest Regressor** AI pipeline.

## 🚀 Project Overview

Air pollution is a global health crisis, and 99% of the world’s population is exposed to unsafe air.  
This project introduces an autonomous drone equipped with sensors and AI to measure and forecast air quality around sensitive areas such as gas stations.

The system provides:
- Real-time **environmental monitoring**
- **AI-based pollution prediction**
- **Autonomous flight missions**
- A fully customizable **simulation environment**

---

## 🎯 Goal

Build an end-to-end intelligent drone system that:

- Collects air quality data (PM2.5, PM10, temperature, humidity, wind, etc.)
- Sends the data through ROS 2 nodes
- Predicts pollution levels in real time using an AI model

---

## 🛠 Technical Implementation

### **Drone Model (PX4 + Gazebo)**

A custom drone model (**drone_air**) was created based on the x500 frame, with:

- PM sensor (PM2.5 & PM10)
- Temperature & humidity sensors
- Wind sensor
- Air pressure/barometer
- GPS, IMU, Airspeed
- Stability tuned for orbit missions

### **Gazebo World**

- Modified Baylands world  
- Added a 3D gas station  
- Added smoke/emission particles  
- Custom lighting for improved visibility  

### **Mission Logic (ROS 2)**

- Drone flies an **autonomous orbit** around the gas station  
- ROS 2 nodes send sensor readings to the AI system  
- Data is saved at mission completion  

---

## 🤖 AI & Data Intelligence System

### **Data Features**

**Real:**
- PM2.5  
- PM10  
- Temperature  
- Humidity  
- Hour  
- Location ID  

**Synthetic:**
- Distance to gas station  
- Wind speed  
- Wind direction  
- Traffic levels  
- Emission strength  

### **Model Training**

- Algorithm: **Random Forest Regressor** (200 trees)
- R² Score: **0.876**
- Average PM2.5 error: **2–3 units**

---

## ⚠️ Problems & Solutions

### **Issue: ROS 2 – Gazebo Bridge Errors**

- Sensor topics were not publishing consistently  
- Real-time streaming to AI was blocked  

### **Solution**

To maintain full system functionality:
- Sensor data was simulated inside Python  
- The AI pipeline worked end-to-end successfully  

---

## ✅ Conclusion

This project delivers a complete pipeline combining simulation, robotics, and AI for pollution prediction.  
It demonstrates how autonomous drones can enhance environmental monitoring and generate real-time insights.
