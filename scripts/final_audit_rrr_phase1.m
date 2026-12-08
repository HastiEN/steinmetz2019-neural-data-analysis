function final_audit_rrr_phase1()
% Source-compatible RRR, trial CV and rank selection on discovery trials only.
root=fileparts(fileparts(mfilename('fullpath')));base=fullfile(root,'data','processed','final_audit');
addpath(fullfile(root,'references','glmnet_matlab'));
load(fullfile(base,'rrr_bases.mat'),'Bfull');
opts=glmnetSet(struct('alpha',.5,'lambda',.5));
folders=dir(fullfile(base,'*','kernel_bank.mat'));
for si=1:numel(folders)
 folder=folders(si).folder; target=fullfile(folder,'rrr_full.mat');
 if exist(target,'file');continue;end
 tic;d=load(fullfile(folder,'kernel_bank.mat'));
 Z=full(d.A*Bfull);odd=logical(d.discovery(:));tid=d.trial_id(:);
 uids=unique(tid(odd));rng(2026+si,'twister');perm=randperm(numel(uids));
 folds=zeros(numel(uids),1);folds(perm)=mod(0:numel(uids)-1,5)+1;
 rankMax=min(50,size(Z,2));nu=size(d.Y,2);
 psum=zeros(rankMax,nu);pss=psum;py=psum;
 ev=odd&logical(d.eval_full(:));N=sum(ev);
 sumY=sum(double(d.Y(ev,:)),1);ssY=sum(double(d.Y(ev,:)).^2,1);
 for fold=1:5
  train=odd&ismember(tid,uids(folds~=fold));test=ev&ismember(tid,uids(folds==fold));
  ztr=Z(train,:);zte=Z(test,1:rankMax);ytr=double(d.Y(train,:));yte=double(d.Y(test,:));
  G=zte'*zte;sumZ=sum(zte,1)';cross=zte'*yte;
  for j=1:nu
   if var(ytr(:,j))<1e-10;continue;end
   fit=glmnet(ztr,ytr(:,j),'gaussian',opts);coef=full(glmnetCoef(fit,.5));
   w=coef(2:rankMax+1);
   psum(:,j)=psum(:,j)+cumsum(w.*sumZ);
   py(:,j)=py(:,j)+cumsum(w.*cross(:,j));
   pss(:,j)=pss(:,j)+diag(cumsum(cumsum(G.*(w*w'),1),2));
  end
  fprintf('%s full fold %d/5, %d neurons, %.1fs\n',folder,fold,nu,toc);
 end
 denom=ssY-sumY.^2/N;
 full_cv=1-((ssY+pss-2*py)-(sumY-psum).^2/N)./denom;
 full_cv(:,denom<1e-10)=0;
 [full_score,full_rank]=max(full_cv,[],1);predictable=full_score>=.02;
 cluster_ids=d.cluster_ids;original_ids=d.original_ids;regions=d.regions;
 save(target,'full_cv','full_score','full_rank','predictable','cluster_ids','original_ids','regions','folds','uids','-v7');
 fprintf('COMPLETE %d/%d: %d / %d predictable, %.1fs\n',si,numel(folders),sum(predictable),nu,toc);
end
end
