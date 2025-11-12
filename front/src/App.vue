<template>
  <el-container>
    <el-header>
      <div style="display: flex; align-items: center; justify-content: space-between; width: 100%">
        <h1>中文情感分析系统</h1>
        <NavBar />
      </div>
    </el-header>
    <el-main>
      <router-view />
    </el-main>
  </el-container>
</template>

<script setup>
import NavBar from './components/NavBar.vue'
</script>

<style>
* {
  margin: 0;
  padding: 0;
  box-sizing: border-box;
}

#app {
  font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif;
}

.el-header {
  background-color: #409eff;
  color: white;
  display: flex;
  align-items: center;
  padding: 0 20px;
  height: 80px !important;
}

.el-header h1 {
  font-size: 24px;
  font-weight: 500;
}

.el-main {
  padding: 20px;
  background-color: #f5f7fa;
  min-height: calc(100vh - 80px);
}
</style>

