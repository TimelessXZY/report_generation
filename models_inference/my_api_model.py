#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
大语言模型API封装类（使用requests库）
提供统一的API调用接口
"""

import json
import requests
import time


class MyAPIModel:
    """大语言模型API封装类（使用requests库）"""
    
    def __init__(self, model, api_key, api_url):
        """
        初始化API模型
        
        Args:
            model: 模型名称
            api_key: API密钥
            api_url: API服务器完整地址（包含路径，如：http://host:port/v1/chat/completions）
        """
        self.__api_key = api_key
        self.__api_url = api_url
        self.model = model
    
    def __req(self, messages, temperature, max_try=5, timeout=1800):
        """
        发送API请求
        
        Args:
            messages: 消息内容（字符串或消息列表）
            max_try: 最大重试次数
            timeout: 请求超时时间（秒）
            
        Returns:
            API返回的文本内容，失败返回None
        """
        # 构建消息列表
        if isinstance(messages, str):
            message_list = [
                {"role": "system", "content": "you are a good assistant"},
                {"role": "user", "content": messages}
            ]
        else:
            message_list = messages
        
        payload = json.dumps({
            "model": self.model,
            "messages": message_list,
            "temperature": temperature
        })
        
        headers = {
            'Authorization': f"Bearer {self.__api_key}",
            'Content-Type': 'application/json',
            'User-Agent': 'Apifox/1.0.0 (https://apifox.com)'
        }
        
        trials = 0
        while trials < max_try:
            try:
                # 请求 OpenAI API
                response = requests.post(
                    self.__api_url, 
                    headers=headers, 
                    data=payload, 
                    timeout=timeout
                )
                
                print(f"response: {response}")
                print(f"response.status_code: {response.status_code}")
                
                if response.status_code == 200:
                    response_data = response.json()
                    return response_data['choices'][0]['message']['content']
                else:
                    print(f"API请求失败，状态码: {response.status_code}")
                    print(f"响应内容: {response.text}")
                    
            except Exception as e:
                trials += 1
                print(f"Error (尝试 {trials}/{max_try}): {e}")
                if trials < max_try:
                    time.sleep(0.2)
                else:
                    print(f"API请求失败，已达到最大重试次数: {e}")
        
        return None
    
    def _chat(self, messages, temperature, max_try=5, timeout=1800):
        """
        发送聊天请求
        
        Args:
            messages: 消息内容（字符串或消息列表）
            max_try: 最大重试次数
            timeout: 请求超时时间（秒）
            
        Returns:
            API返回的文本内容
        """
        response = self.__req(messages, temperature, max_try=max_try, timeout=timeout)
        return response
    
    def chat(self, messages, temperature, model=None, finish_try=5, timeout=1800):
        """
        发送聊天请求（兼容原函数接口）
        
        Args:
            messages: 消息内容
            model: 模型名称（如果提供则临时使用，否则使用初始化时的模型）
            finish_try: 最大重试次数
            timeout: 请求超时时间（秒）
            
        Returns:
            API返回的文本内容
        """
        # 如果指定了模型，临时保存原模型
        original_model = self.model
        if model:
            self.model = model
        
        try:
            response = self._chat(messages, temperature, max_try=finish_try, timeout=timeout)
        finally:
            # 恢复原模型
            if model:
                self.model = original_model
        
        return response

