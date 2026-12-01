#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
大语言模型API封装类
提供统一的API调用接口
"""

import time
from openai import OpenAI


class APIModel:
    """大语言模型API封装类"""
    
    def __init__(self, model, api_key, api_url, timeout=120):
        """
        初始化API模型
        
        Args:
            model: 模型名称
            api_key: API密钥
            api_url: API服务器地址（完整URL，如 "https://yunwu.ai/v1"）
            timeout: 请求超时时间（秒），默认120秒
        """
        self.model = model
        # 初始化 OpenAI 客户端
        self.client = OpenAI(
            base_url=api_url,
            api_key=api_key,
            timeout=timeout
        )
    
    def __req(self, text, temperature, max_try=5, system_message=None):
        """
        发送API请求
        
        Args:
            text: 输入文本
            temperature: 温度参数
            max_try: 最大重试次数
            system_message: 可选的系统消息
            
        Returns:
            API返回的文本内容，失败返回None
        """
        # 构建 messages 列表
        messages = []
        if system_message:
            messages.append({"role": "system", "content": system_message})
        messages.append({"role": "user", "content": text})
        
        trials = 0
        while trials < max_try:
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=temperature
                )
                return response.choices[0].message.content
            except Exception as e:
                trials += 1
                if trials < max_try:
                    time.sleep(0.2)
                else:
                    print(f"API请求失败: {e}")
        return None
    
    def chat(self, text, temperature=1, system_message=None):
        """
        发送聊天请求
        
        Args:
            text: 输入文本
            temperature: 温度参数，控制输出的随机性，默认1
            system_message: 可选的系统消息，用于设置助手的行为
            
        Returns:
            API返回的文本内容
        """
        response = self.__req(text, temperature=temperature, max_try=5, system_message=system_message)
        return response

