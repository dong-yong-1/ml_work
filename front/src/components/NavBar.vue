<template>
  <el-menu
    :default-active="activeIndex"
    mode="horizontal"
    router
    style="border-bottom: 1px solid #e6e6e6"
  >
    <el-menu-item index="/train">
      <el-icon><Operation /></el-icon>
      <span>模型训练</span>
    </el-menu-item>
    <el-menu-item index="/predict">
      <el-icon><Search /></el-icon>
      <span>情感预测</span>
    </el-menu-item>
    <el-menu-item index="/models">
      <el-icon><List /></el-icon>
      <span>模型列表</span>
    </el-menu-item>
  </el-menu>
</template>

<script setup>
import { computed } from 'vue'
import { useRoute } from 'vue-router'
import { Operation, Search, List } from '@element-plus/icons-vue'

const route = useRoute()
const activeIndex = computed(() => route.path)
</script>

