nums=[3,4,3,5,3]

def canPartition(nums):
        """
        :type nums: List[int]
        :rtype: bool
        """ 
        if sum(nums) % 2==1:
            return False
        d={str(nums[i:i+2]) : abs(nums[i]-nums[i+1]) for i in range(len(nums)-1)}
        for i in range(2,len(nums)):
            for j in range(len(nums)-i):
                array=nums[j:j+i+1]

                left=array[0]
                right=array[-1]

                left_arr=d[str(array[:-1])]
                right_arr=d[str(array[1:])]

                d[str(array)]=min(abs(left_arr-right),abs(right_arr-left))
        print(d)
        if d[str(nums)] != 0:
            return False
        return True
                
                    
print(canPartition(nums))
